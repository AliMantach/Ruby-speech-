# frozen_string_literal: true

# ============================================================================
# N-gram Language Model — Pure Ruby Implementation
# ============================================================================
#
# Estimates the probability of word sequences from a text corpus.
# Supports unigram, bigram, and trigram (order 1, 2, 3).
#
# P("go forward ten meters") =
#   P(go) × P(forward|go) × P(ten|go,forward) × P(meters|forward,ten)
#
# SMOOTHING:
# Raw counts produce zero probabilities for unseen n-grams. We use
# "backoff with discounting" to handle this:
#   - Kneser-Ney smoothing (best quality)
#   - Add-k smoothing (simplest)
#   - Witten-Bell smoothing (good balance)
#
# TRAINING: Simple counting from a text corpus (no audio needed).
#
# The trained model is equivalent to PocketSphinx's .DMP / .lm files.
# ============================================================================

require_relative '../utils/math_utils'

module RubySpeech
  module LanguageModel
    class NGram
      attr_reader :order, :vocab, :vocab_size

      START_TOKEN = "<s>"
      END_TOKEN   = "</s>"
      UNK_TOKEN   = "<UNK>"

      # @param order [Integer] n-gram order (1=unigram, 2=bigram, 3=trigram)
      # @param config [Hash] configuration from default.yml[:language_model]
      def initialize(order: 3, config: {})
        @order = order
        @config = {
          discount_method: :kneser_ney,
          add_k_value: 0.01,
          min_count: 1,
          vocabulary_size: 0,  # 0 = unlimited
          unk_token: UNK_TOKEN,
          start_token: START_TOKEN,
          end_token: END_TOKEN
        }.merge(config)

        # N-gram count storage: counts[n] is a Hash mapping tuple → count
        # counts[1] = { ["the"] => 5423, ["cat"] => 231, ... }
        # counts[2] = { ["the", "cat"] => 87, ... }
        # counts[3] = { ["the", "cat", "sat"] => 12, ... }
        @counts = {}
        (1..@order).each { |n| @counts[n] = Hash.new(0) }

        @vocab = {}
        @vocab_size = 0
        @total_unigrams = 0

        # Backoff weights (computed after training)
        @backoff_weights = {}
        (1...@order).each { |n| @backoff_weights[n] = {} }

        # Word ↔ integer ID mapping (set by build_vocabulary; used for fast
        # packed-binary n-gram keys in save_binary / load_binary)
        @word_to_id = nil
        @id_to_word = nil
      end

      # ====================================================================
      # TRAINING: Count n-grams from a text corpus
      #
      # @param text_corpus [String] path to text file OR raw text string
      #   Each line is treated as a sentence.
      # ====================================================================
      def train(text_corpus)
        RubySpeech.logger.info "Training #{@order}-gram language model..."
        train_start = Process.clock_gettime(Process::CLOCK_MONOTONIC)

        # Read corpus
        text = File.exist?(text_corpus.to_s) ? File.read(text_corpus) : text_corpus
        sentences = text.split("\n").map(&:strip).reject(&:empty?)
        total = sentences.length

        RubySpeech.logger.info "  Processing #{total} sentences..."

        # Step 1: Tokenize once and count words simultaneously
        #   (Avoids double-tokenization — previous code tokenized in both
        #    Step 1 and Step 3, doubling regex/split work)
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        word_counts = Hash.new(0)
        # Intern (freeze/dedup) strings so repeated words share memory
        string_cache = {}
        tokenized = Array.new(total)

        sentences.each_with_index do |sentence, i|
          tokens = tokenize(sentence).map! do |w|
            string_cache[w] ||= w.freeze
          end
          tokens.each { |w| word_counts[w] += 1 }
          tokenized[i] = tokens

          if (i + 1) % 50_000 == 0
            elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
            rate = (i + 1) / elapsed
            eta = ((total - i - 1) / rate).round(1)
            RubySpeech.logger.info "    Tokenized #{i + 1}/#{total} (#{rate.round(0)} sent/s, ETA: #{eta}s)"
          end
        end
        t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        RubySpeech.logger.info "  Tokenization: #{(t1 - t0).round(2)}s (#{string_cache.size} unique words)"

        # Step 2: Build vocabulary (optionally limited to top-N words)
        build_vocabulary(word_counts)
        word_counts = nil # free memory

        # Step 3: Count n-grams — parallel if corpus is large enough
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        count_ngrams_parallel(tokenized)
        t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        RubySpeech.logger.info "  N-gram counting: #{(t1 - t0).round(2)}s"

        tokenized = nil    # free memory
        string_cache = nil

        @total_unigrams = @counts[1].values.sum

        # Step 4: Compute backoff weights for smoothing
        compute_backoff_weights

        elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - train_start
        RubySpeech.logger.info "  Vocabulary: #{@vocab_size} words"
        RubySpeech.logger.info "  Unigrams: #{@counts[1].size}"
        RubySpeech.logger.info "  Bigrams: #{@counts[2].size}" if @order >= 2
        RubySpeech.logger.info "  Trigrams: #{@counts[3].size}" if @order >= 3
        RubySpeech.logger.info "  Total training time: #{elapsed.round(2)}s"
        RubySpeech.logger.info "Language model training complete."
      end

      # ====================================================================
      # Query: Get log probability of a word given context
      #
      # @param word [String] the word
      # @param context [Array<String>] preceding words (up to order-1)
      # @return [Float] log10 probability
      # ====================================================================
      def log_prob(word, context = [])
        word = map_to_vocab(word)
        context = context.map { |w| map_to_vocab(w) }

        # Trim context to max order - 1
        context = context.last(@order - 1) if context.length >= @order

        case @config[:discount_method].to_sym
        when :kneser_ney
          kneser_ney_log_prob(word, context)
        when :add_k
          add_k_log_prob(word, context)
        when :witten_bell
          witten_bell_log_prob(word, context)
        else
          add_k_log_prob(word, context)
        end
      end

      # ====================================================================
      # Score a full sentence
      #
      # @param sentence [String] the sentence to score
      # @return [Float] total log10 probability
      # ====================================================================
      def score_sentence(sentence)
        words = tokenize(sentence).map { |w| map_to_vocab(w) }
        words = [START_TOKEN] + words + [END_TOKEN]

        total = 0.0
        (1...words.length).each do |i|
          context_start = [0, i - @order + 1].max
          context = words[context_start...i]
          total += log_prob(words[i], context)
        end
        total
      end

      # ====================================================================
      # Generate next word given context (for testing/debugging)
      # ====================================================================
      def predict_next(context)
        context = context.map { |w| map_to_vocab(w) }.last(@order - 1)
        best_word = nil
        best_prob = -Float::INFINITY

        @vocab.each_key do |word|
          p = log_prob(word, context)
          if p > best_prob
            best_prob = p
            best_word = word
          end
        end

        best_word
      end

      # ====================================================================
      # Perplexity — measures how well the model predicts test data
      # Lower perplexity = better model
      #
      # PP = 2^(-1/N * Σ log2 P(w_i | context))
      # ====================================================================
      def perplexity(test_text)
        text = File.exist?(test_text.to_s) ? File.read(test_text) : test_text
        sentences = text.split("\n").map(&:strip).reject(&:empty?)

        total_log_prob = 0.0
        total_words = 0

        sentences.each do |sentence|
          words = tokenize(sentence).map { |w| map_to_vocab(w) }
          words = [START_TOKEN] + words + [END_TOKEN]

          (1...words.length).each do |i|
            context_start = [0, i - @order + 1].max
            context = words[context_start...i]
            total_log_prob += log_prob(words[i], context)
            total_words += 1
          end
        end

        # Convert log10 to log2 for perplexity
        avg_log2_prob = (total_log_prob / Math.log10(2)) / total_words
        2.0 ** (-avg_log2_prob)
      end

      # ====================================================================
      # Save / Load  (binary format — loads in seconds instead of minutes)
      #
      # Binary format "RSLM v1":
      #   Header:  magic(4) version(4) order(4) vocab_size(4) total_unigrams(8)
      #   Vocab:   vocab_size × [ word_len(2) word_bytes ]
      #   Config:  json_len(4) config_json
      #   N-gram counts (n=1..order):
      #     n(4) num_entries(4) entries: num_entries × [ key(n×4) count(4) ]
      #   Backoff tables:
      #     total_bigram_types(4)
      #     For n=2..order: n(4) num(4) entries: num × [ key((n-1)×4) count(4) ]
      #     num_continuation_counts(4)
      #     entries: num × [ word_id(4) count(4) ]
      # ====================================================================
      def save(filepath)
        bin_path = filepath.sub(/(\.[^.]+)$/, '.bin\1')
        save_binary(bin_path)
        RubySpeech.logger.info "Language model saved to #{bin_path}"
      end

      def self.load(filepath)
        # Try binary sidecar first (fast), fall back to JSON (slow)
        bin_path = filepath.sub(/(\.[^.]+)$/, '.bin\1')
        if File.exist?(bin_path)
          return load_binary(bin_path)
        end
        require 'json'
        RubySpeech.logger.info "  (Binary cache missing — loading JSON, this will be slow)"
        data = JSON.parse(File.read(filepath), symbolize_names: true)

        lm = new(order: data[:order], config: data[:config] || {})
        vocab = data[:vocab].transform_keys(&:to_s)
        lm.instance_variable_set(:@vocab, vocab)
        lm.instance_variable_set(:@vocab_size, vocab.size)
        lm.instance_variable_set(:@total_unigrams, data[:total_unigrams])

        counts = {}
        data[:counts].each do |n_str, pairs|
          n = n_str.to_s.to_i
          counts[n] = Hash.new(0)
          pairs.each { |pair| counts[n][pair.first] = pair.last }
        end
        lm.instance_variable_set(:@counts, counts)
        lm.send(:compute_backoff_weights)
        lm
      end

      # ------------------------------------------------------------------
      # Binary save — converts any key format (Array or packed String)
      # to packed uint32 binary keys and writes the compact binary file.
      # ------------------------------------------------------------------
      def save_binary(filepath)
        require 'json'
        build_word_to_id!
        unk_id = @word_to_id[UNK_TOKEN] || 0

        # Ensure backoff tables exist
        compute_backoff_weights unless @context_word_types && !@context_word_types.empty?

        # Helper: write a counts hash (Array or packed keys → binary)
        write_counts = lambda do |f, h, key_words|
          f.write([h.size].pack('V'))
          sample = h.first&.first
          if sample.is_a?(Array)
            h.each do |key, cnt|
              f.write(key.map { |w| @word_to_id[w] || unk_id }.pack('V*'))
              f.write([cnt].pack('V'))
            end
          else
            h.each do |key, cnt|
              f.write(key)
              f.write([cnt].pack('V'))
            end
          end
        end

        File.open(filepath, 'wb') do |f|
          # Header
          f.write('RSLM')
          f.write([1, @order, @id_to_word.size, @total_unigrams].pack('VVVq<'))

          # Vocab
          @id_to_word.each do |w|
            b = w.b
            f.write([b.bytesize].pack('v'))
            f.write(b)
          end

          # Config
          cj = JSON.generate(@config || {})
          f.write([cj.bytesize].pack('V'))
          f.write(cj)

          # N-gram counts
          (1..@order).each do |n|
            f.write([n].pack('V'))
            write_counts.call(f, @counts[n] || {}, n)
          end

          # Backoff: total_bigram_types + context_word_types
          f.write([@total_bigram_types].pack('V'))
          (2..@order).each do |n|
            f.write([n].pack('V'))
            write_counts.call(f, @context_word_types[n] || {}, n - 1)
          end

          # Continuation counts (word → count)
          cc = @continuation_counts || {}
          f.write([cc.size].pack('V'))
          cc.each do |word, cnt|
            f.write([@word_to_id[word] || unk_id, cnt].pack('VV'))
          end
        end
      end

      # ------------------------------------------------------------------
      # Binary load — reads the compact binary file, bypassing JSON.
      # Loads with packed binary string keys; probability lookup methods
      # use pack_key() to encode queries at call time.
      # ------------------------------------------------------------------
      def self.load_binary(filepath)
        require 'json'
        RubySpeech.logger.info "  Loading binary LM from #{filepath}..."
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        raw = File.binread(filepath)
        pos = 0

        magic = raw[pos, 4]; pos += 4
        raise "Not an RSLM binary file: #{filepath}" unless magic == 'RSLM'

        _version, order, vocab_size = raw[pos, 12].unpack('VVV'); pos += 12
        total_unigrams              = raw[pos, 8].unpack1('q<');   pos += 8

        # Vocab
        id_to_word = Array.new(vocab_size)
        word_to_id = {}
        vocab_size.times do |i|
          wlen = raw[pos, 2].unpack1('v'); pos += 2
          w    = raw[pos, wlen].force_encoding('UTF-8').freeze; pos += wlen
          id_to_word[i] = w
          word_to_id[w] = i
        end
        vocab = {}
        id_to_word.each { |w| vocab[w] = true }

        # Config
        cjlen  = raw[pos, 4].unpack1('V'); pos += 4
        config = JSON.parse(raw[pos, cjlen]); pos += cjlen
        config = config.transform_keys(&:to_sym)

        # N-gram counts
        counts = {}
        order.times do
          n        = raw[pos, 4].unpack1('V'); pos += 4
          num      = raw[pos, 4].unpack1('V'); pos += 4
          h        = Hash.new(0)
          kb       = n * 4          # bytes per key
          eb       = kb + 4         # bytes per entry (key + count)
          entries  = raw[pos, num * eb]
          epos     = 0
          num.times do
            key      = entries[epos, kb].freeze; epos += kb
            cnt      = entries[epos, 4].unpack1('V'); epos += 4
            h[key]   = cnt
          end
          counts[n] = h
          pos += num * eb
        end

        # Backoff tables
        total_bigram_types = raw[pos, 4].unpack1('V'); pos += 4
        context_word_types = {}
        (order - 1).times do
          n    = raw[pos, 4].unpack1('V'); pos += 4
          num  = raw[pos, 4].unpack1('V'); pos += 4
          h    = Hash.new(0)
          kb   = (n - 1) * 4
          eb   = kb + 4
          entries = raw[pos, num * eb]
          epos = 0
          num.times do
            key    = entries[epos, kb].freeze; epos += kb
            cnt    = entries[epos, 4].unpack1('V'); epos += 4
            h[key] = cnt
          end
          context_word_types[n] = h
          pos += num * eb
        end

        num_cc             = raw[pos, 4].unpack1('V'); pos += 4
        continuation_counts = Hash.new(0)
        num_cc.times do
          wid, cnt                   = raw[pos, 8].unpack('VV'); pos += 8
          continuation_counts[id_to_word[wid]] = cnt
        end

        elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
        RubySpeech.logger.info "  Binary LM loaded in #{elapsed.round(2)}s"
        RubySpeech.logger.info "  Backoff tables ready."

        lm = new(order: order, config: config)
        lm.instance_variable_set(:@vocab,               vocab)
        lm.instance_variable_set(:@vocab_size,          vocab_size)
        lm.instance_variable_set(:@total_unigrams,      total_unigrams)
        lm.instance_variable_set(:@counts,              counts)
        lm.instance_variable_set(:@word_to_id,          word_to_id)
        lm.instance_variable_set(:@id_to_word,          id_to_word)
        lm.instance_variable_set(:@context_word_types,  context_word_types)
        lm.instance_variable_set(:@continuation_counts, continuation_counts)
        lm.instance_variable_set(:@total_bigram_types,  total_bigram_types)
        lm
      end

      private

      # ====================================================================
      # Parallel n-gram counting using Ractors (Ruby 3.0+)
      #
      # Splits tokenized sentences into chunks, counts in parallel across
      # CPU cores, then merges results. Falls back to sequential for small
      # datasets or if Ractors are unavailable.
      # ====================================================================
      def count_ngrams_parallel(tokenized)
        require 'etc'
        num_workers = [Etc.nprocessors, 8].min

        # Only parallelize if dataset is large enough to offset overhead but
        # not so large that Ractor deep-copy exhausts RAM.
        # Each Ractor deep-copies its chunk — 8 × chunk strings ≈ 3× extra RAM.
        # Above ~500K sentences that risks OOM on 16 GB machines.
        if num_workers <= 1 || tokenized.length < 5_000 ||
           tokenized.length > 500_000 || !ractors_available?
          RubySpeech.logger.info "  Counting n-grams sequentially..."
          count_ngrams_sequential(tokenized)
          return
        end

        RubySpeech.logger.info "  Counting n-grams with #{num_workers} parallel workers..."

        # Prepare shareable data for Ractors
        vocab_keys = @vocab.keys.map(&:freeze).freeze
        order = @order
        st = START_TOKEN.freeze
        et = END_TOKEN.freeze
        unk = UNK_TOKEN.freeze

        # Split into chunks
        chunk_size = (tokenized.length.to_f / num_workers).ceil
        chunks = tokenized.each_slice(chunk_size).to_a

        # Launch Ractors — each counts n-grams for its chunk independently
        ractors = chunks.map do |chunk|
          # Deep-copy chunk data for Ractor isolation
          chunk_copy = chunk.map { |tokens| tokens.map(&:dup) }
          Ractor.new(chunk_copy, vocab_keys, order, st, et, unk) do |sents, vkeys, ord, s_tok, e_tok, u_tok|
            vset = {}
            vkeys.each { |k| vset[k] = true }

            counts = {}
            (1..ord).each { |n| counts[n] = Hash.new(0) }

            sents.each do |tokens|
              words = [s_tok] + tokens.map { |w| vset.key?(w) ? w : u_tok } + [e_tok]
              (1..ord).each do |n|
                words.each_cons(n) { |ngram| counts[n][ngram] += 1 }
              end
            end

            # Convert to arrays for Ractor transfer
            counts.each_with_object({}) do |(n, h), out|
              out[n] = h.to_a
            end
          end
        end

        # Merge results from all workers
        ractors.each do |r|
          chunk_counts = r.take
          chunk_counts.each do |n, pairs|
            n_int = n.is_a?(String) ? n.to_i : n
            pairs.each { |ngram, count| @counts[n_int][ngram] += count }
          end
        end
      end

      # Sequential fallback
      def count_ngrams_sequential(tokenized)
        total = tokenized.length
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

        tokenized.each_with_index do |tokens, i|
          words = [START_TOKEN] + tokens.map { |w| map_to_vocab(w) } + [END_TOKEN]
          (1..@order).each do |n|
            words.each_cons(n) { |ngram| @counts[n][ngram] += 1 }
          end

          if (i + 1) % 50_000 == 0
            elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
            rate = (i + 1) / elapsed
            eta = ((total - i - 1) / rate).round(1)
            RubySpeech.logger.info "    Counted #{i + 1}/#{total} (#{rate.round(0)} sent/s, ETA: #{eta}s)"
          end
        end
      end

      # Check if Ractors are usable in this Ruby version
      def ractors_available?
        defined?(Ractor) && RUBY_VERSION >= '3.0'
      rescue
        false
      end

      # ====================================================================
      # Tokenization — lowercase, split on whitespace, remove punctuation
      # ====================================================================
      def tokenize(sentence)
        sentence.downcase.gsub(/[^a-z0-9'\s-]/, '').split
      end

      # ====================================================================
      # Build vocabulary from word counts
      # ====================================================================
      def build_vocabulary(word_counts)
        # Add special tokens
        @vocab = { START_TOKEN => true, END_TOKEN => true, UNK_TOKEN => true }

        # Sort by frequency, take top N if limited
        sorted_words = word_counts.sort_by { |_, c| -c }

        max_vocab = @config[:vocabulary_size]
        if max_vocab && max_vocab > 0
          sorted_words = sorted_words.first(max_vocab)
        end

        sorted_words.each do |word, count|
          next if count < (@config[:min_count] || 1)
          @vocab[word] = true
        end

        @vocab_size = @vocab.size
        build_word_to_id!
      end

      # Build word↔id tables from @vocab (idempotent)
      def build_word_to_id!
        return if @word_to_id && !@word_to_id.empty?
        @id_to_word = @vocab.keys
        @word_to_id = {}
        @id_to_word.each_with_index { |w, i| @word_to_id[w] = i }
      end

      # Encode an array of words into a frozen packed binary key.
      # Returns the original Array when @word_to_id is not set (legacy path).
      def pack_key(words)
        return words unless @word_to_id
        unk_id = @word_to_id[UNK_TOKEN] || 0
        words.map { |w| @word_to_id[w] || unk_id }.pack('V*').freeze
      end

      # Map word to vocab (UNK if not in vocabulary)
      def map_to_vocab(word)
        @vocab.key?(word) ? word : UNK_TOKEN
      end

      # ====================================================================
      # Add-k Smoothing (simplest)
      #
      # P(w|context) = (count(context, w) + k) / (count(context) + k * V)
      # ====================================================================
      def add_k_log_prob(word, context)
        k = @config[:add_k_value] || 0.01
        n = context.length + 1
        ngram_key   = pack_key(context + [word])
        context_key = pack_key(context)

        if n == 1
          count = @counts[1][ngram_key] || 0
          prob = (count + k) / (@total_unigrams + k * @vocab_size)
        else
          ngram_count   = @counts[n][ngram_key] || 0
          context_count = @counts[n - 1][context_key] || 0
          prob = (ngram_count + k) / (context_count + k * @vocab_size)
        end

        Math.log10([prob, 1.0e-10].max)
      end

      # ====================================================================
      # Kneser-Ney Smoothing (best quality)
      #
      # Uses absolute discounting + distributional continuation probability:
      #   P_KN(w|context) = max(count(context,w) - d, 0) / count(context)
      #                     + λ(context) * P_KN(w|shorter_context)
      #
      # Where d ≈ 0.75 (discount) and λ is chosen to make probabilities sum to 1.
      # ====================================================================
      def kneser_ney_log_prob(word, context)
        d = 0.75  # Absolute discount
        n = context.length + 1

        if n == 1
          continuation_count = @continuation_counts[word] || 0
          prob = @total_bigram_types > 0 ? continuation_count.to_f / @total_bigram_types : 1.0 / @vocab_size
          return Math.log10([prob, 1.0e-10].max)
        end

        ngram_key     = pack_key(context + [word])
        context_key   = pack_key(context)
        ngram_count   = @counts[n][ngram_key] || 0
        context_count = @counts[n - 1][context_key] || 0

        if context_count == 0
          return kneser_ney_log_prob(word, context[1..])
        end

        discounted     = [ngram_count - d, 0.0].max / context_count
        num_word_types = @context_word_types[n][context_key] || 0
        lambda_weight  = (d * num_word_types) / context_count
        backoff_prob   = 10.0 ** kneser_ney_log_prob(word, context[1..])

        prob = discounted + lambda_weight * backoff_prob
        Math.log10([prob, 1.0e-10].max)
      end

      # ====================================================================
      # Witten-Bell Smoothing
      #
      # P_WB(w|context) = count(context,w) > 0 ?
      #   count(context,w) / (count(context) + T(context))
      #   : T(context) / (count(context) + T(context)) * P_WB(w|shorter_context)
      #
      # Where T(context) = number of unique word types following context
      # ====================================================================
      def witten_bell_log_prob(word, context)
        n = context.length + 1

        if n == 1
          ngram_key = pack_key([word])
          count = @counts[1][ngram_key] || 0
          prob = (count + 1.0) / (@total_unigrams + @vocab_size)
          return Math.log10([prob, 1.0e-10].max)
        end

        ngram_key     = pack_key(context + [word])
        context_key   = pack_key(context)
        ngram_count   = @counts[n][ngram_key] || 0
        context_count = @counts[n - 1][context_key] || 0

        if context_count == 0
          return witten_bell_log_prob(word, context[1..])
        end

        num_types = @context_word_types[n][context_key] || 0

        if ngram_count > 0
          prob = ngram_count.to_f / (context_count + num_types)
        else
          lambda_weight = num_types.to_f / (context_count + num_types)
          backoff_prob  = 10.0 ** witten_bell_log_prob(word, context[1..])
          prob = lambda_weight * backoff_prob
        end

        Math.log10([prob, 1.0e-10].max)
      end

      # Compute backoff weights (pre-computation for faster queries).
      # Works with both Array keys (training / JSON load) and packed binary
      # string keys (binary load).
      def compute_backoff_weights
        RubySpeech.logger.info "  Pre-computing backoff tables..."

        # Detect key type: packed binary String vs Array
        sample_key   = @counts[1]&.first&.first
        packed_keys  = sample_key.is_a?(String)

        @context_word_types = {}
        (2..@order).each do |n|
          @context_word_types[n] = Hash.new(0)
          @counts[n].each_key do |key|
            context_key = packed_keys ? key[0, key.bytesize - 4].freeze : key[0...-1]
            @context_word_types[n][context_key] += 1
          end
        end

        @continuation_counts = Hash.new(0)
        if @counts[2]
          @counts[2].each_key do |key|
            if packed_keys
              last_id = key[4, 4].unpack1('V')
              @continuation_counts[@id_to_word[last_id]] += 1
            else
              @continuation_counts[key.last] += 1
            end
          end
        end
        @total_bigram_types = @counts[2]&.size || 0

        RubySpeech.logger.info "  Backoff tables ready."
      end
    end
  end
end
