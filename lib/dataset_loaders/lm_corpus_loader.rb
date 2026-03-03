# frozen_string_literal: true

# ============================================================================
# LM Corpus Loader — Loads text corpora for language model training
# ============================================================================
#
# Supports:
#   1. LibriSpeech LM corpus (plain text, one sentence per line)
#   2. Wikipedia dumps (can be preprocessed with wikiextractor)
#   3. Any plain text file (one sentence per line)
#
# LibriSpeech LM corpus download:
#   https://www.openslr.org/11/
#   File: librispeech-lm-norm.txt.gz (~1.6GB compressed)
#
# ============================================================================

module RubySpeech
  module DatasetLoaders
    class LMCorpus
      attr_reader :sentences

      # @param paths [Array<String>] paths to text corpus files
      def initialize(*paths)
        @paths = paths.flatten
        @sentences = []
      end

      # ====================================================================
      # Load text from all corpus files
      #
      # @param max_sentences [Integer, nil] limit number of sentences
      # @param min_words [Integer] minimum words per sentence to include
      # @return [Array<String>] array of sentences
      # ====================================================================
      def load(max_sentences: nil, min_words: 3)
        RubySpeech.logger.info "Loading LM corpus..."

        @paths.each do |path|
          unless File.exist?(path)
            RubySpeech.logger.warn "  Corpus file not found: #{path}"
            next
          end

          RubySpeech.logger.info "  Reading #{path}..."

          if path.end_with?('.gz')
            load_gzipped(path, min_words, max_sentences)
          else
            load_text(path, min_words, max_sentences)
          end

          break if max_sentences && @sentences.length >= max_sentences
        end

        @sentences = @sentences.first(max_sentences) if max_sentences
        RubySpeech.logger.info "  Loaded #{@sentences.length} sentences"
        @sentences
      end

      # ====================================================================
      # Get the corpus as a single string (for LM training)
      # ====================================================================
      def to_text
        @sentences.join("\n")
      end

      private

      def load_text(path, min_words, max_sentences = nil)
        File.foreach(path, encoding: 'utf-8') do |line|
          break if max_sentences && @sentences.length >= max_sentences

          line = line.strip
          next if line.empty?
          next if line.start_with?('#')  # skip comments

          # Basic cleaning
          cleaned = clean_sentence(line)
          words = cleaned.split
          next if words.length < min_words

          @sentences << cleaned

          if @sentences.length % 10_000 == 0
            RubySpeech.logger.info "    #{@sentences.length} sentences loaded..."
          end
        end
      end

      def load_gzipped(path, min_words, max_sentences = nil)
        require 'zlib'
        Zlib::GzipReader.open(path, encoding: 'utf-8') do |gz|
          gz.each_line do |line|
            break if max_sentences && @sentences.length >= max_sentences

            line = line.strip
            next if line.empty?

            cleaned = clean_sentence(line)
            words = cleaned.split
            next if words.length < min_words

            @sentences << cleaned

            if @sentences.length % 10_000 == 0
              RubySpeech.logger.info "    #{@sentences.length} sentences loaded..."
            end
          end
        end
      end

      def clean_sentence(sentence)
        sentence
          .downcase
          .gsub(/[^a-z0-9'\s-]/, '')  # remove non-alphanumeric
          .gsub(/\s+/, ' ')           # collapse whitespace
          .strip
      end
    end
  end
end
