#!/usr/bin/env ruby
# frozen_string_literal: true

# ============================================================================
# train_language_model.rb — Train N-gram Language Model
# ============================================================================
#
# Usage:
#   ruby bin/train_language_model.rb [options]
#
# This script:
#   1. Loads a text corpus (LibriSpeech LM corpus, Wikipedia dump, or any text)
#   2. Trains a trigram (3-gram) language model with Kneser-Ney smoothing
#   3. Evaluates perplexity on held-out data
#   4. Saves the trained model
#
# Prerequisites:
#   - Text corpus files in datasets/lm_corpus/
#
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'

# ─── Configuration ───────────────────────────────────────────────────────────
config = RubySpeech::Configuration.new
lm_config = config[:language_model] || {}
paths = config[:paths] || {}

# Parse command-line arguments
corpus_path  = ARGV.find { |a| a.start_with?('--corpus=') }&.split('=', 2)&.last
corpus_path ||= paths[:text_corpus_dir] || 'data/text_corpus'
order        = ARGV.find { |a| a.start_with?('--order=') }&.split('=')&.last&.to_i || lm_config[:order] || 3
max_sents    = ARGV.find { |a| a.start_with?('--max=') }&.split('=')&.last&.to_i
output_path  = ARGV.find { |a| a.start_with?('--output=') }&.split('=', 2)&.last
output_path ||= paths[:language_model_file] || 'models/trained/language/trigram.lm'

RubySpeech.logger.info "=" * 70
RubySpeech.logger.info "  RubySpeech Language Model Training"
RubySpeech.logger.info "=" * 70
RubySpeech.logger.info "  Corpus:   #{corpus_path}"
RubySpeech.logger.info "  Order:    #{order}-gram"
RubySpeech.logger.info "  Max sent: #{max_sents || 'all'}"
RubySpeech.logger.info "  Output:   #{output_path}"
RubySpeech.logger.info "=" * 70

# ─── Step 1: Load Text Corpus ────────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 1/4] Loading text corpus..."

corpus_files = if File.directory?(corpus_path)
  Dir.glob(File.join(corpus_path, '**', '*.{txt,gz}'))
elsif File.exist?(corpus_path)
  [corpus_path]
else
  RubySpeech.logger.error "Corpus not found: #{corpus_path}"
  RubySpeech.logger.info "Place text files in datasets/lm_corpus/"
  RubySpeech.logger.info "Download LibriSpeech LM corpus from: https://www.openslr.org/11/"
  exit 1
end

if corpus_files.empty?
  RubySpeech.logger.error "No corpus files found in #{corpus_path}"
  exit 1
end

corpus_loader = RubySpeech::DatasetLoaders::LMCorpus.new(corpus_files)
sentences = corpus_loader.load(max_sentences: max_sents)

if sentences.empty?
  RubySpeech.logger.error "No sentences loaded from corpus!"
  exit 1
end

# ─── Step 2: Split into train/test ───────────────────────────────────────────
RubySpeech.logger.info "\n[Step 2/4] Splitting train/test (95%/5%)..."

shuffled = sentences.shuffle(random: Random.new(42))
split_idx = (shuffled.length * 0.95).to_i
train_sentences = shuffled[0...split_idx]
test_sentences  = shuffled[split_idx..]

RubySpeech.logger.info "  Train: #{train_sentences.length} sentences"
RubySpeech.logger.info "  Test:  #{test_sentences.length} sentences"

# ─── Step 3: Train Language Model ────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 3/4] Training #{order}-gram language model..."

lm = RubySpeech::LanguageModel::NGram.new(
  order: order,
  config: lm_config
)

train_text = train_sentences.join("\n")
lm.train(train_text)

# ─── Step 4: Evaluate & Save ─────────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 4/4] Evaluating and saving..."

# Evaluate perplexity on test set
if test_sentences.length > 0
  test_text = test_sentences.first(1000).join("\n")  # limit for speed
  perplexity = lm.perplexity(test_text)
  RubySpeech.logger.info "  Test perplexity: #{perplexity.round(2)}"
  RubySpeech.logger.info "  (Lower is better. Typical values: 100-300 for general English)"
end

# Save model
require 'fileutils'
FileUtils.mkdir_p(File.dirname(output_path))
lm.save(output_path)

RubySpeech.logger.info "\n" + "=" * 70
RubySpeech.logger.info "  Language model training complete!"
RubySpeech.logger.info "  Model saved to: #{output_path}"
RubySpeech.logger.info "  Vocabulary size: #{lm.vocab_size}"
RubySpeech.logger.info "=" * 70
