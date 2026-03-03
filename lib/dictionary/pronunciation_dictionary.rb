# frozen_string_literal: true

# ============================================================================
# Pronunciation Dictionary — Maps Words → Phoneme Sequences
# ============================================================================
#
# Used to convert word transcriptions into phoneme sequences for training
# and decoding. Format is compatible with CMU Pronouncing Dictionary:
#
#   GO     G OW
#   FORWARD  F AO R W ER D
#   THE    DH AH
#   THE(2) DH IY         ← alternate pronunciation
#
# Standard ARPAbet phoneme set (39 phones for CMU dict):
#   AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N
#   NG OW OY P R S SH T TH UH UW V W Y Z ZH + SIL (silence)
#
# ============================================================================

module RubySpeech
  module Dictionary
    class PronunciationDictionary
      attr_reader :entries        # word → [phoneme_sequence, ...]
      attr_reader :phoneme_set    # Set of all phonemes seen

      SILENCE_PHONE = "SIL"

      def initialize
        @entries = {}
        @phoneme_set = {}
        # Always include silence
        @phoneme_set[SILENCE_PHONE] = true
      end

      # ====================================================================
      # Load a CMU-format dictionary file
      #
      # File format (one word per line):
      #   WORD  PH1 PH2 PH3
      #   WORD(2)  PH1 PH4 PH5    ← alternate pronunciation
      #
      # @param filepath [String] path to dictionary file
      # ====================================================================
      def load(filepath)
        RubySpeech.logger.info "Loading pronunciation dictionary from #{filepath}..."

        File.readlines(filepath, encoding: 'utf-8').each do |line|
          line = line.strip
          next if line.empty? || line.start_with?(';;;') || line.start_with?('#')

          # Split on first whitespace(s)
          parts = line.split(/\s+/, 2)
          next if parts.length < 2

          word = parts[0].upcase
          phones = parts[1].split

          # Remove stress markers from vowels (e.g., "AH0" → "AH")
          phones = phones.map { |p| p.gsub(/[0-9]/, '') }

          # Remove variant number from word: "THE(2)" → "THE"
          base_word = word.sub(/\(\d+\)$/, '')

          @entries[base_word] ||= []
          @entries[base_word] << phones

          # Track all phonemes
          phones.each { |p| @phoneme_set[p] = true }
        end

        RubySpeech.logger.info "  Loaded #{@entries.size} words, #{@phoneme_set.size} phonemes"
        self
      end

      # ====================================================================
      # Look up a word's phoneme sequence
      #
      # @param word [String] the word to look up
      # @param variant [Integer] which pronunciation variant (0 = first)
      # @return [Array<String>] phoneme sequence, or nil if not found
      # ====================================================================
      def lookup(word, variant = 0)
        word = word.upcase
        return nil unless @entries.key?(word)
        @entries[word][variant]
      end

      # ====================================================================
      # Convert a sentence (string of words) to a phoneme sequence.
      # Adds SIL at start and end.
      # OOV words fall back to rule-based G2P instead of blocking the
      # whole utterance. Returns nil only if the sentence is empty.
      #
      # @param sentence [String] "go forward ten meters"
      # @return [Array<String>] phoneme sequence, or nil if empty
      # ====================================================================
      def sentence_to_phones(sentence)
        words = sentence.strip.split(/\s+/)
        return nil if words.empty?

        phones = [SILENCE_PHONE]

        words.each do |word|
          word_phones = lookup(word) || g2p(word)
          next if word_phones.nil? || word_phones.empty?
          phones.concat(word_phones)
        end

        phones << SILENCE_PHONE
        phones
      end

      # ====================================================================
      # Rule-based letter-to-sound (G2P) for OOV words.
      # Covers common English digraphs and consonant/vowel patterns.
      # Not perfect for foreign names but consistent for training.
      #
      # @param word [String] uppercase word
      # @return [Array<String>] ARPAbet phones
      # ====================================================================
      def g2p(word)
        word = word.upcase.gsub(/[^A-Z']/, '')
        return [] if word.empty?

        # Handle possessives: DEBRAY'S → phones for DEBRAY + Z
        if word.end_with?("'S")
          base = lookup(word.chomp("'S")) || g2p_letters(word.chomp("'S"))
          return base + ['Z']
        end
        # Strip remaining apostrophes and try lookup on base
        stripped = word.delete("'")
        return lookup(stripped) || g2p_letters(stripped) if stripped != word

        g2p_letters(word)
      end

      private

      # Core letter-to-phone conversion (no apostrophe handling)
      def g2p_letters(word)  # rubocop:disable Metrics/CyclomaticComplexity
        phones = []
        i = 0
        n = word.length

        while i < n
          ch2 = word[i, 2]
          ch1 = word[i]

          # ── Digraphs (checked before single letters) ────────────────────
          consumed2 = case ch2
                      when 'TH' then ['TH']
                      when 'SH' then ['SH']
                      when 'CH' then ['CH']
                      when 'WH' then ['W']
                      when 'PH' then ['F']
                      when 'CK' then ['K']
                      when 'NG' then ['NG']
                      when 'QU' then ['K', 'W']
                      when 'GH' then []           # usually silent
                      when 'OA' then ['OW']
                      when 'OO' then ['UW']
                      when 'OU' then ['AW']
                      when 'OW' then ['OW']
                      when 'OI' then ['OY']
                      when 'AU', 'AW' then ['AO']
                      when 'AY', 'AI' then ['EY']
                      when 'EA', 'EE' then ['IY']
                      when 'EI', 'EY' then ['EY']
                      when 'EW' then ['Y', 'UW']
                      when 'IE' then ['IY']
                      when 'UI', 'UE' then ['UW']
                      end

          if consumed2
            phones.concat(consumed2)
            i += 2
            next
          end

          # ── Single letters ───────────────────────────────────────────────
          nc = word[i + 1]           # next character (may be nil)
          ph = case ch1
               when 'A' then ['AE']
               when 'B' then ['B']
               when 'C' then (%w[E I Y].include?(nc) ? ['S'] : ['K'])
               when 'D' then ['D']
               when 'E' then (i == n - 1 ? [] : ['EH'])   # final-E silent
               when 'F' then ['F']
               when 'G' then (%w[E I Y].include?(nc) ? ['JH'] : ['G'])
               when 'H' then ['HH']
               when 'I' then ['IH']
               when 'J' then ['JH']
               when 'K' then (nc == 'N' ? [] : ['K'])     # silent KN-
               when 'L' then ['L']
               when 'M' then ['M']
               when 'N' then ['N']
               when 'O' then ['AO']
               when 'P' then ['P']
               when 'Q' then ['K']
               when 'R' then ['R']
               when 'S' then ['S']
               when 'T' then ['T']
               when 'U' then ['AH']
               when 'V' then ['V']
               when 'W' then ['W']
               when 'X' then ['K', 'S']
               when 'Y' then (i == 0 ? ['Y'] : ['IY'])
               when 'Z' then ['Z']
               else []
               end

          phones.concat(ph)
          i += 1
        end

        phones.empty? ? ['AH'] : phones
      end

      public

      # ====================================================================
      # Get sorted list of all phonemes
      # ====================================================================
      def phonemes
        @phoneme_set.keys.sort
      end

      # ====================================================================
      # Build triphone label for a single phone with given left/right context.
      # Format: "LC-C+RC"  (e.g. "SIL-HH+AW")
      # ====================================================================
      def self.triphone_label(left_ctx, phone, right_ctx)
        "#{left_ctx}-#{phone}+#{right_ctx}"
      end

      # ====================================================================
      # Return the center phone extracted from a triphone label.
      # "SIL-HH+AW" → "HH". Returns the string unchanged if not a triphone.
      # ====================================================================
      def self.triphone_center(label)
        m = label.match(/\A.+-(.+)\+.+\z/)
        m ? m[1] : label
      end

      # ====================================================================
      # Convert a word's base phone sequence to word-internal triphone labels.
      # Boundaries use left_ctx / right_ctx (default SIL for word boundaries).
      #
      # "THE" → [DH, AH]  →  ["SIL-DH+AH", "DH-AH+SIL"]
      #
      # @param word [String] word to look up (uppercase)
      # @param left_ctx  [String] phone to use as left context at word start
      # @param right_ctx [String] phone to use as right context at word end
      # @return [Array<String>, nil] triphone labels, or nil if word unknown
      # ====================================================================
      def word_to_triphones(word, left_ctx: SILENCE_PHONE, right_ctx: SILENCE_PHONE)
        phones = lookup(word) || g2p(word)
        return nil if phones.nil? || phones.empty?

        n = phones.length
        phones.each_with_index.map do |ph, i|
          lc = i == 0       ? left_ctx  : phones[i - 1]
          rc = i == n - 1   ? right_ctx : phones[i + 1]
          self.class.triphone_label(lc, ph, rc)
        end
      end

      # ====================================================================
      # Convert a sentence to a flat triphone phone sequence for training.
      # Uses cross-word context (last phone of prev word / first of next word)
      # so triphones capture the real coarticulation at word boundaries.
      #
      # Returns: ["SIL", "SIL-HH+AW", "HH-AW+R", ..., "SIL"]
      # SIL tokens are kept at start/end like sentence_to_phones.
      #
      # @param sentence [String]
      # @return [Array<String>, nil]
      # ====================================================================
      def sentence_to_triphone_phones(sentence)
        words = sentence.strip.split(/\s+/)
        return nil if words.empty?

        # Build per-word phone arrays (only for words we can pronounce)
        word_phones = words.filter_map do |word|
          ph = lookup(word) || g2p(word)
          (ph.nil? || ph.empty?) ? nil : ph
        end

        return nil if word_phones.empty?

        n_words = word_phones.length
        result  = [SILENCE_PHONE]

        word_phones.each_with_index do |phones, wi|
          n_ph = phones.length
          phones.each_with_index do |ph, pi|
            lc = if pi > 0
                   phones[pi - 1]
                 elsif wi > 0
                   word_phones[wi - 1].last   # last phone of previous word
                 else
                   SILENCE_PHONE
                 end

            rc = if pi < n_ph - 1
                   phones[pi + 1]
                 elsif wi < n_words - 1
                   word_phones[wi + 1].first  # first phone of next word
                 else
                   SILENCE_PHONE
                 end

            result << self.class.triphone_label(lc, ph, rc)
          end
        end

        result << SILENCE_PHONE
        result
      end

      # ====================================================================
      # Add a word manually
      # ====================================================================
      def add_word(word, phones)
        word = word.upcase
        @entries[word] ||= []
        @entries[word] << phones
        phones.each { |p| @phoneme_set[p] = true }
      end

      # ====================================================================
      # Generate a minimal dictionary from a list of sentences
      # (Uses only words actually needed for training)
      # ====================================================================
      def subset_for_sentences(sentences)
        needed_words = {}
        sentences.each do |sentence|
          sentence.strip.split(/\s+/).each { |w| needed_words[w.upcase] = true }
        end

        sub_dict = PronunciationDictionary.new
        needed_words.each_key do |word|
          if @entries.key?(word)
            @entries[word].each { |phones| sub_dict.add_word(word, phones) }
          else
            RubySpeech.logger.warn "  Missing word: #{word}"
          end
        end

        sub_dict
      end

      # ====================================================================
      # Save / Load
      # ====================================================================
      def save(filepath)
        File.open(filepath, 'w') do |f|
          @entries.sort.each do |word, variants|
            variants.each_with_index do |phones, idx|
              label = idx == 0 ? word : "#{word}(#{idx + 1})"
              f.puts "#{label}\t#{phones.join(' ')}"
            end
          end
        end
        RubySpeech.logger.info "Dictionary saved to #{filepath}"
      end

      # ====================================================================
      # Download and install CMU Pronouncing Dictionary
      # ====================================================================
      def self.download_cmudict(output_path)
        require 'open-uri'
        url = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
        RubySpeech.logger.info "Downloading CMU dictionary from #{url}..."

        begin
          content = URI.open(url).read
          File.write(output_path, content)
          RubySpeech.logger.info "  Saved to #{output_path}"
        rescue StandardError => e
          RubySpeech.logger.error "  Download failed: #{e.message}"
          RubySpeech.logger.info "  Please download manually from #{url}"
        end

        output_path
      end
    end
  end
end
