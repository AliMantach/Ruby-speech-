# frozen_string_literal: true

# ============================================================================
# Viterbi Beam-Search Decoder — Pure Ruby Implementation
# ============================================================================
#
# Finds the most likely word sequence given:
#   - MFCC feature frames (from audio)
#   - Acoustic model (GMM-HMMs for each phoneme)
#   - Language model (N-gram)
#   - Pronunciation dictionary (word → phonemes)
#
# Search equation (Bayes' theorem):
#   W* = argmax_W  P(O|W) × P(W)^α × e^β
#
# Where:
#   P(O|W) = acoustic model score (GMM-HMMs)
#   P(W)   = language model score (N-gram)
#   α      = language model weight (typically ~9.5)
#   β      = word insertion penalty (controls verbosity)
#
# BEAM SEARCH: Instead of exploring ALL possible word sequences (impossible
# for large vocabularies), we prune paths whose score falls below:
#   best_score - beam_width
# This keeps only the most promising hypotheses alive.
#
# ============================================================================

require_relative '../utils/math_utils'

module RubySpeech
  module Decoder
    class ViterbiDecoder
      attr_reader :acoustic_model   # Hash: phone → HMM
      attr_reader :language_model   # LanguageModel::NGram
      attr_reader :dictionary       # Dictionary::PronunciationDictionary
      attr_reader :config           # decoder configuration

      # Word-end hypothesis: tracks a partial decoding result
      WordHypothesis = Struct.new(:word, :score, :prev_hyp, :end_frame, :words_so_far)

      # @param acoustic_model [Hash] phone_name → AcousticModel::HMM
      # @param language_model [LanguageModel::NGram]
      # @param dictionary [Dictionary::PronunciationDictionary]
      # @param config [Hash] decoder config from default.yml[:decoder]
      # @param vocabulary [Array<String>, nil] limit word network to these words
      #        (nil = full dictionary; pass a list for fast decoding)
      def initialize(acoustic_model:, language_model:, dictionary:, config: {}, vocabulary: nil)
        @acoustic_model = acoustic_model
        @language_model = language_model
        @dictionary = dictionary
        @config = {
          beam_width: 1.0e-50,
          lm_weight: 1.0,
          word_insertion_penalty: 0.1,   # log(0.1)=-2.3/word; prevents over-segmentation
          beam_size: 50,                 # word-synchronous beam width (50 gives good quality/speed tradeoff)
          max_active_hypotheses: 500,
          per_frame_offset: 0.0,         # (unused — normalization now done per-call via mean subtraction)
          normalize_ac: true,            # subtract per-frame mean across words to get discriminative signal
          acoustic_scale: 1.0            # multiplier on normalized ac score (tune 0.1–1.0 after retraining)
        }.merge(config)
        @vocabulary = vocabulary  # nil = full dict

        # Pre-build word → phone-HMM-state network
        @word_network = build_word_network

        # Pre-build native data structures if C extension available
        if defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
          @native_ready = false
          build_native_structures
        end
      end

      # ====================================================================
      # Set / update vocabulary (rebuilds word network + native structures)
      # Call this AFTER initialize if you want to limit words for speed.
      #
      # @param word_list [Array<String>] uppercase words
      # ====================================================================
      def set_vocabulary(word_list)
        @vocabulary = word_list
        @word_network = build_word_network
        if defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
          build_native_structures
        end
      end

      # ====================================================================
      # Fast native decode — emission table pre-computed in C, then
      # word-synchronous beam search in Ruby.
      #
      # Key fixes vs old greedy:
      #   1. AC score de-normalised (×frames) → same scale as LM log-prob.
      #   2. Beam of N paths instead of 1 → survives wrong first words.
      #   3. Frame cache: score_all_words called at most once per unique
      #      start frame across all active hypotheses.
      #   4. WIP=0.1 (log≈-2.3/word) prevents over-segmentation.
      #
      # Falls back to decode_greedy if native structures not ready.
      # ====================================================================
      def decode_fast(features)
        return decode_greedy(features) unless @native_ready

        num_frames = features.length
        return { text: "", score: 0.0, words: [] } if num_frames == 0

        feat_dim    = features[0].length
        lm_weight    = @config[:lm_weight]
        wip_log      = @config.key?(:wip_log) ? @config[:wip_log].to_f : Math.log(@config[:word_insertion_penalty])
        spp          = @native_spp
        beam_size    = @config[:beam_size]
        normalize_ac = @config[:normalize_ac] != false
        ac_scale     = (@config[:acoustic_scale] || 1.0).to_f

        # ── Emit table: pre-computed once [phones × spp × frames] ──────────
        emit_packed = RubySpeech::Native.precompute_emit(
          features.flatten, num_frames, feat_dim,
          @native_hmm_flat, @native_hmm_offsets,
          @native_phone_list.length, spp
        )

        # ── Acoustic score cache keyed by start frame ───────────────────────
        score_cache = {}
        get_scores  = ->(frame) {
          score_cache[frame] ||= RubySpeech::Native.score_all_words(
            emit_packed, @native_phone_list.length, spp, num_frames, frame,
            @native_word_seqs_flat, @native_word_seq_offsets,
            @native_word_seq_lengths, @native_words.length,
            @native_trans_packed
          )
        }

        # ── Word-synchronous beam search ────────────────────────────────────
        # Each element: [cumulative_score, next_frame, words_arr, context(≤3)]
        beam      = [[0.0, 0, [], ["<s>"]]]
        completed = []
        # max_steps: upper bound on word count. avg ~8 frames/word → frames/8 words.
        # Capped at 500 to avoid infinite loops on degenerate input.
        max_steps = [((num_frames / 4.0).ceil), 500].min

        max_steps.times do
          # Peel off any hypotheses that consumed all frames
          active, done = beam.partition { |h| h[1] < num_frames }
          completed.concat(done)
          break if active.empty?

          # Collect unique start frames across active hypotheses so we only
          # call score_all_words once per frame (cache is already doing this,
          # but we also limit candidates to distinct frames for speed).
          # Format: [new_score, next_frame, parent_idx, word_idx]
          candidates = []

          active.each_with_index do |(score, frame, _words, context), pi|
            ac_scores, end_frames = get_scores.call(frame)
            ctx = context.last(2).map(&:downcase)

            # ── Acoustic normalisation: subtract per-frame mean ─────────────
            # ac_scores[wi] is already the per-frame-averaged Viterbi score.
            # Problem: all words score ≈ +50 (GMM log-det dominates).
            # Fix: subtract the mean across valid words → correct word scores
            # above average (+1 to +3), wrong words below (−1 to −2).
            # This makes the acoustic discriminative signal visible to the decoder.
            if normalize_ac
              valid_sum = 0.0
              valid_cnt = 0
              ac_scores.each do |s|
                next if s <= -1e299
                valid_sum += s
                valid_cnt += 1
              end
              ac_mean = valid_cnt > 0 ? valid_sum / valid_cnt : 0.0
            else
              ac_mean = 0.0
            end

            @native_words.each_with_index do |word, wi|
              ac = ac_scores[wi]
              next if ac <= -1e299
              next if word == "<SIL>"

              ac_rel    = (ac - ac_mean) * ac_scale  # discriminative signal (scaled)
              lm        = @language_model.log_prob(word.downcase, ctx)
              new_score = score + ac_rel + lm_weight * lm + wip_log

              candidates << [new_score, end_frames[wi] + 1, pi, wi]
            end
          end

          break if candidates.empty?

          # Global beam pruning — keep only top beam_size
          candidates.sort_by! { |c| -c[0] }
          candidates = candidates.first(beam_size)

          # Materialise new beam (allocate arrays only for survivors)
          beam = candidates.map do |new_score, next_frame, pi, wi|
            _, _, words, context = active[pi]
            word = @native_words[wi]
            [new_score, next_frame, words + [word], (context + [word]).last(3)]
          end
        end

        # Best hypothesis among completed + any still-active paths
        best = (completed + beam).max_by { |h| h[0] }
        return { text: "", score: 0.0, words: [] } unless best

        words = best[2].reject { |w| %w[<s> </s> <SIL>].include?(w) }
        { text: words.join(" "), score: best[0], words: words }
      end

      # ====================================================================
      # MAIN DECODE FUNCTION
      #
      # Takes MFCC features and returns the best word sequence (hypothesis).
      #
      # @param features [Array<Array<Float>>] MFCC feature frames
      # @return [Hash] { text: "go forward", score: -1234.5, words: [...] }
      # ====================================================================
      def decode(features)
        return { text: "", score: 0.0, words: [] } if features.empty?

        num_frames = features.length
        lm_weight = @config[:lm_weight]
        wip = Math.log(@config[:word_insertion_penalty])

        # ================================================================
        # Token-passing Viterbi decoding
        #
        # We maintain a list of active "word-end hypotheses"
        # Each hypothesis represents a partial sentence decoded so far
        # ================================================================

        # Initialize with sentence-start
        initial_hyp = WordHypothesis.new("<s>", 0.0, nil, -1, ["<s>"])
        active_hypotheses = [initial_hyp]

        best_complete = nil  # best hypothesis that reaches the end

        # For each word in vocabulary, try to match it starting at each word boundary
        frame = 0
        while frame < num_frames
          new_hypotheses = []

          active_hypotheses.each do |prev_hyp|
            start_frame = prev_hyp.end_frame + 1
            next if start_frame >= num_frames

            # Try each word in the vocabulary
            @word_network.each do |word, phone_sequence|
              # Score this word's phoneme sequence against the audio
              word_score, end_frame = score_word(
                features, start_frame, phone_sequence
              )
              next if word_score.nil?
              next if end_frame >= num_frames

              # Language model score
              context = prev_hyp.words_so_far.last(2)
              lm_score = @language_model.log_prob(word.downcase, context.map(&:downcase))

              # Combined score
              total_score = prev_hyp.score + word_score + (lm_weight * lm_score) + wip

              new_hyp = WordHypothesis.new(
                word,
                total_score,
                prev_hyp,
                end_frame,
                prev_hyp.words_so_far + [word]
              )

              new_hypotheses << new_hyp
            end
          end

          break if new_hypotheses.empty?

          # Beam pruning: keep only hypotheses within beam_width of the best
          best_score = new_hypotheses.map(&:score).max
          beam_threshold = best_score + Math.log(@config[:beam_width])

          active_hypotheses = new_hypotheses
            .select { |h| h.score >= beam_threshold }
            .sort_by { |h| -h.score }
            .first(@config[:max_active_hypotheses])

          # Check if any hypothesis has consumed all frames
          active_hypotheses.each do |hyp|
            if hyp.end_frame >= num_frames - 1
              if best_complete.nil? || hyp.score > best_complete.score
                best_complete = hyp
              end
            end
          end

          # Move frame pointer to the earliest unconsumed frame
          if active_hypotheses.any?
            frame = active_hypotheses.map(&:end_frame).min + 1
          else
            break
          end
        end

        # Use best complete hypothesis, or best active one
        best = best_complete || active_hypotheses&.max_by(&:score)

        if best
          words = best.words_so_far.reject { |w| w == "<s>" || w == "</s>" }
          { text: words.join(" "), score: best.score, words: words }
        else
          { text: "", score: -Float::INFINITY, words: [] }
        end
      end

      # ====================================================================
      # Simplified single-pass decoder (faster, good for demos)
      #
      # Instead of full beam search, does greedy left-to-right matching:
      # At each position, try all words, pick the best scoring one,
      # advance past it, repeat.
      # ====================================================================
      def decode_greedy(features)
        return { text: "", score: 0.0, words: [] } if features.empty?

        words_found = []
        total_score = 0.0
        frame = 0
        prev_words = ["<s>"]

        while frame < features.length
          best_word = nil
          best_score = -Float::INFINITY
          best_end = frame

          @word_network.each do |word, phone_sequence|
            word_score, end_frame = score_word(features, frame, phone_sequence)
            next if word_score.nil?

            # Add LM score
            context = prev_words.last(2)
            lm_score = @language_model.log_prob(word.downcase, context.map(&:downcase))
            combined = word_score + @config[:lm_weight] * lm_score

            if combined > best_score
              best_score = combined
              best_word = word
              best_end = end_frame
            end
          end

          if best_word
            words_found << best_word
            total_score += best_score
            prev_words << best_word
            frame = best_end + 1
          else
            frame += 1  # skip frame if nothing matches
          end
        end

        result_words = words_found.reject { |w| w == "<s>" || w == "</s>" || w == "<SIL>" }
        { text: result_words.join(" "), score: total_score, words: result_words }
      end

      private

      # ====================================================================
      # Build word network: word → array of phone HMMs
      # If @vocabulary is set, only include those words (fast path).
      # ====================================================================
      def build_word_network
        network  = {}
        word_set = @vocabulary ? @vocabulary.map(&:upcase).to_set : nil

        @dictionary.entries.each do |word, variants|
          next if word_set && !word_set.include?(word.upcase)

          phones = variants.first
          next if phones.nil?

          hmms = phones.map { |p| @acoustic_model[p] }
          next if hmms.any?(&:nil?)

          network[word] = hmms
        end

        if @acoustic_model["SIL"]
          network["<SIL>"] = [@acoustic_model["SIL"]]
        end

        RubySpeech.logger.info "Word network: #{network.size} words"
        network
      end

      # ====================================================================
      # Build native C data structures for fast decoding.
      # Called once at init and again on set_vocabulary.
      # ====================================================================
      def build_native_structures
        @native_ready = false
        return unless defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
        return if @word_network.empty?

        # Ordered phone list (alphabetical for consistency)
        @native_phone_list = @acoustic_model.keys.sort
        phone_to_idx = @native_phone_list.each_with_index.to_h

        # States per phone (all HMMs must have same spp)
        @native_spp = @acoustic_model.values.first.num_states

        # Feature dimension from first GMM
        feat_dim = @acoustic_model.values.first.gmms.first.means_flat.length /
                   @acoustic_model.values.first.gmms.first.num_components

        # Build hmm_flat + hmm_offsets for ALL phones in acoustic model
        @native_hmm_flat    = []
        @native_hmm_offsets = []

        @native_phone_list.each do |phone|
          hmm = @acoustic_model[phone]
          @native_hmm_offsets << @native_hmm_flat.length

          hmm.gmms.each do |gmm|
            @native_hmm_flat << gmm.num_components.to_f
            @native_hmm_flat.concat(gmm.weights)
            @native_hmm_flat.concat(gmm.log_normconsts)
            @native_hmm_flat.concat(gmm.means_flat)
            @native_hmm_flat.concat(gmm.inv_variances_flat)
          end
          hmm.log_transitions.each { |row| @native_hmm_flat.concat(row) }
        end

        # Extract transition matrices once (phone-indexed, not utterance-specific)
        @native_trans_packed = RubySpeech::Native.extract_transitions(
          @native_hmm_flat, @native_hmm_offsets,
          @native_phone_list.length, @native_spp, feat_dim
        )

        # Detect whether the acoustic model uses triphone labels
        # (any key contains "-" and "+", e.g. "SIL-HH+AW").
        @using_triphones = @acoustic_model.keys.any? { |k| k.include?('-') && k.include?('+') }

        # For triphone models, pre-build a center-phone → triphone fallback map.
        # Used when a word's exact word-internal triphone is not in the model.
        if @using_triphones
          @center_to_triphone = {}
          @native_phone_list.each do |p|
            ctr = ::RubySpeech::Dictionary::PronunciationDictionary.triphone_center(p)
            @center_to_triphone[ctr] ||= p  # first triphone found for each center
          end
        end

        # Build word phone-index sequences
        @native_words           = []
        @native_word_seqs_flat  = []
        @native_word_seq_offsets = []
        @native_word_seq_lengths = []

        @word_network.each do |word, _hmm_list|
          next if word == "<SIL>"

          if @using_triphones
            # Use word-internal triphone sequence (SIL context at boundaries).
            triphones = @dictionary.word_to_triphones(word)
            next unless triphones && !triphones.empty?

            # Resolve each triphone label to a phone index, with fallback:
            #   1. Exact triphone match   (e.g. "SIL-DH+AH")
            #   2. Any triphone with same center phone
            #   3. Skip word if still unresolvable
            idxs = triphones.map do |t|
              phone_to_idx[t] ||
                (ctr = ::RubySpeech::Dictionary::PronunciationDictionary.triphone_center(t);
                 fb = @center_to_triphone[ctr]; fb ? phone_to_idx[fb] : nil)
            end
            next if idxs.any?(&:nil?)
          else
            phones = @dictionary.lookup(word)
            next unless phones && !phones.empty?
            idxs = phones.map { |p| phone_to_idx[p] }
            next if idxs.any?(&:nil?)
          end

          @native_words << word
          @native_word_seq_offsets << @native_word_seqs_flat.length
          @native_word_seq_lengths << idxs.length
          @native_word_seqs_flat.concat(idxs)
        end

        RubySpeech.logger.info "Native decoder ready: #{@native_words.length} words, " \
                               "#{@native_phone_list.length} phones"
        @native_ready = true
      rescue => e
        RubySpeech.logger.warn "Native decoder setup failed: #{e.message}"
        @native_ready = false
      end

      # ====================================================================
      # Score a word (sequence of phone HMMs) against features starting
      # at a given frame.
      #
      # Uses flat Viterbi across concatenated phone HMMs.
      #
      # @param features [Array<Array<Float>>] all MFCC frames
      # @param start_frame [Integer] where to start matching
      # @param phone_hmms [Array<HMM>] sequence of phone HMMs for this word
      # @return [Float, Integer] (score, end_frame) or [nil, nil]
      # ====================================================================
      def score_word(features, start_frame, phone_hmms)
        states_per_phone = phone_hmms.first.num_states
        total_states = phone_hmms.length * states_per_phone
        min_frames = phone_hmms.length  # at least 1 frame per phone

        max_frames = [total_states * 10, features.length - start_frame].min
        return nil, nil if max_frames < min_frames

        # Build composite state list
        composite = phone_hmms.each_with_index.flat_map { |hmm, pi|
          Array.new(states_per_phone) { |si| { hmm: hmm, si: si, pi: pi } }
        }

        # Viterbi trellis (only as wide as needed)
        prev_scores = Array.new(total_states, -Float::INFINITY)
        prev_scores[0] = composite[0][:hmm].emission_log_prob(0, features[start_frame])

        best_end_score = -Float::INFINITY
        best_end_frame = start_frame

        (1...max_frames).each do |t|
          frame_idx = start_frame + t
          break if frame_idx >= features.length

          curr_scores = Array.new(total_states, -Float::INFINITY)

          total_states.times do |j|
            cs = composite[j]
            hmm = cs[:hmm]
            si  = cs[:si]
            pi  = cs[:pi]

            emission = hmm.emission_log_prob(si, features[frame_idx])
            best = -Float::INFINITY

            # Self-loop
            score = prev_scores[j] + hmm.log_transition(si, si)
            best = score if score > best

            # From previous state in same phone
            if si > 0 && j > 0
              prev_cs = composite[j - 1]
              if prev_cs[:pi] == pi
                score = prev_scores[j - 1] + hmm.log_transition(si - 1, si)
                best = score if score > best
              end
            end

            # From last state of previous phone
            if si == 0 && pi > 0 && j > 0
              prev_j = j - 1
              prev_cs = composite[prev_j]
              if prev_cs[:pi] == pi - 1 && prev_cs[:si] == states_per_phone - 1
                prev_hmm = prev_cs[:hmm]
                score = prev_scores[prev_j] + prev_hmm.log_transition(states_per_phone - 1, states_per_phone)
                best = score if score > best
              end
            end

            curr_scores[j] = best + emission
          end

          prev_scores = curr_scores

          # Check if last state has a good score (word completed)
          last_score = prev_scores[total_states - 1]
          if last_score > best_end_score && t >= min_frames - 1
            best_end_score = last_score
            best_end_frame = frame_idx
          end
        end

        if best_end_score > -Float::INFINITY
          [best_end_score, best_end_frame]
        else
          [nil, nil]
        end
      end
    end
  end
end
