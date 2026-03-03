#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true
$stderr.sync = true

# ============================================================================
# train_acoustic_model.rb — Train GMM-HMM Acoustic Model
# ============================================================================
#
# Usage:
#   ruby bin/train_acoustic_model.rb [options]
#
# This script:
#   1. Loads a pronunciation dictionary (CMU dict)
#   2. Loads a speech dataset (LibriSpeech or TIMIT)
#   3. Extracts MFCC features from all audio files
#   4. Trains GMM-HMM acoustic models using Baum-Welch (EM) algorithm
#   5. Saves the trained model to models/trained/acoustic/
#
# Prerequisites:
#   - ffmpeg or sox installed (for audio conversion)
#   - Dictionary file at data/dictionary/cmudict.dict
#   - Dataset in datasets/librispeech/ or datasets/timit/
#
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'

# ─── Configuration ───────────────────────────────────────────────────────────
config = RubySpeech::Configuration.new
am_config = config[:acoustic_model] || {}
train_config = config[:training] || {}
mfcc_config = config[:mfcc] || {}
paths = config[:paths] || {}

# Parse command-line arguments
dataset_type  = ARGV.find { |a| a.start_with?('--dataset=') }&.split('=')&.last || 'librispeech'
_max_arg      = ARGV.find { |a| a.start_with?('--max=') }&.split('=')&.last
max_utts      = _max_arg ? _max_arg.to_i : 1000  # 0 = all utterances
num_workers   = ARGV.find { |a| a.start_with?('--workers=') }&.split('=')&.last&.to_i || 1
dict_path     = ARGV.find { |a| a.start_with?('--dict=') }&.split('=')&.last
dict_path   ||= paths[:dictionary_file] || 'data/dictionary/cmudict.dict'
output_dir    = ARGV.find { |a| a.start_with?('--output=') }&.split('=')&.last
output_dir  ||= paths[:acoustic_model_dir] || 'models/trained/acoustic'
features_dir  = ARGV.find { |a| a.start_with?('--features=') }&.split('=', 2)&.last
features_dir ||= paths[:features_dir] || 'data/features'
use_cache     = ARGV.include?('--no-cache') ? false : true
# --triphone flag: train context-dependent triphone models instead of monophones
use_triphones = ARGV.include?('--triphone') || (am_config[:use_triphones] == true)
# --init-from=PATH: warm-start triphone models from a trained monophone model.
# If not set but --triphone is active, auto-detect the default model directory.
_init_arg     = ARGV.find { |a| a.start_with?('--init-from=') }&.split('=', 2)&.last
init_from_path = if _init_arg
                   _init_arg
                 elsif use_triphones
                   default_mono = paths[:acoustic_model_dir] || 'models/trained/acoustic'
                   File.exist?(File.join(default_mono, 'acoustic_model.json')) ? default_mono : nil
                 end

# Check if feature cache exists
cache_available = use_cache && File.exist?(File.join(features_dir, 'manifest.json'))

RubySpeech.logger.info "=" * 70
RubySpeech.logger.info "  RubySpeech Acoustic Model Training"
RubySpeech.logger.info "=" * 70
RubySpeech.logger.info "  Dataset:     #{dataset_type}"
RubySpeech.logger.info "  Max utts:    #{max_utts}"
RubySpeech.logger.info "  Workers:     #{num_workers}"
RubySpeech.logger.info "  Dictionary:  #{dict_path}"
RubySpeech.logger.info "  Output:      #{output_dir}"
RubySpeech.logger.info "  Features:    #{cache_available ? features_dir + ' (cached)' : 'extract from audio'}"
RubySpeech.logger.info "  Model type:  #{use_triphones ? 'TRIPHONE (context-dependent)' : 'monophone'}"
RubySpeech.logger.info "  Warm-start:  #{init_from_path || '(flat-start from scratch)'}"
RubySpeech.logger.info "=" * 70

# ─── Step 1: Load Pronunciation Dictionary ───────────────────────────────────
RubySpeech.logger.info "\n[Step 1/5] Loading pronunciation dictionary..."

unless File.exist?(dict_path)
  RubySpeech.logger.info "  Dictionary not found. Downloading CMU dict..."
  RubySpeech::Dictionary::PronunciationDictionary.download_cmudict(dict_path)
end

dictionary = RubySpeech::Dictionary::PronunciationDictionary.new
dictionary.load(dict_path)

# ─── Step 2 & 3: Load Features (from cache or extract from audio) ────────────

training_data = []

if cache_available
  # ── FAST PATH: Build lightweight training refs from cache manifest ──
  # Features are NOT loaded into the main process memory.
  # flat_start_init and em_workers each load .feat files from disk directly.
  RubySpeech.logger.info "\n[Step 2/5] Reading feature cache manifest..."

  cache = RubySpeech::Features::FeatureCache.new(features_dir)
  feature_dim_cached = cache.feature_dim

  manifest_entries = cache.manifest[:utterances]
  manifest_entries = manifest_entries.first(max_utts) if max_utts > 0
  RubySpeech.logger.info "  Using #{manifest_entries.length} utterances (max=#{max_utts == 0 ? 'all' : max_utts})"

  # Phone mapping happens here (not during feature extraction)
  mode_label = use_triphones ? 'triphone' : 'phone'
  RubySpeech.logger.info "\n[Step 3/5] Mapping transcripts to #{mode_label} sequences..."
  oov_count = 0
  manifest_entries.each do |entry|
    feat_path = File.join(features_dir, entry[:feat_file])
    next unless File.exist?(feat_path)
    phones = use_triphones \
      ? dictionary.sentence_to_triphone_phones(entry[:transcript]) \
      : dictionary.sentence_to_phones(entry[:transcript])
    if phones.nil?
      oov_count += 1
      next
    end
    training_data << {
      feat_path: feat_path,
      phones: phones
    }
  end

  RubySpeech.logger.info "  Mapped #{training_data.length} utterances"
  RubySpeech.logger.info "  Skipped #{oov_count} utterances (OOV words)" if oov_count > 0
  RubySpeech.logger.info "  Feature dimensionality: #{feature_dim_cached}"
else
  # ── SLOW PATH: Extract features from audio ──
  RubySpeech.logger.info "\n[Step 2/5] Loading dataset..."
  RubySpeech.logger.info "  TIP: Run `ruby bin/extract_features.rb` first to cache features"

  case dataset_type.downcase
  when 'librispeech'
    librispeech_dir = paths[:librispeech_dir] || 'data/audio/librispeech'
    loader = RubySpeech::DatasetLoaders::LibriSpeech.new(
      librispeech_dir,
      subsets: ['train-clean-100']
    )
  when 'timit'
    timit_dir = paths[:timit_dir] || 'data/audio/timit'
    loader = RubySpeech::DatasetLoaders::TIMIT.new(
      timit_dir,
      subsets: ['TRAIN']
    )
  else
    RubySpeech.logger.error "Unknown dataset type: #{dataset_type}"
    exit 1
  end

  utterances = loader.load(max_utterances: max_utts)

  if utterances.empty?
    RubySpeech.logger.error "No utterances loaded! Check your dataset path."
    exit 1
  end

  RubySpeech.logger.info "\n[Step 3/5] Extracting MFCC features..."

  mfcc_extractor = RubySpeech::Features::MFCC.new(mfcc_config)
  RubySpeech.logger.info "  Feature dimensionality: #{mfcc_extractor.feature_dim}"

  loader.each_training_sample(mfcc_extractor, dictionary) do |sample|
    training_data << {
      features: sample[:features],
      phones: sample[:phones]
    }

    if training_data.length % 100 == 0
      RubySpeech.logger.info "  Extracted features for #{training_data.length} utterances..."
    end
  end
end

RubySpeech.logger.info "  Total training utterances: #{training_data.length}"

if training_data.empty?
  RubySpeech.logger.error "No valid training data! Check dictionary coverage."
  exit 1
end

# ─── Step 4: Train Acoustic Model ────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 4/5] Training acoustic model..."

feat_dim = cache_available ? feature_dim_cached : mfcc_extractor.feature_dim

if use_triphones
  # Collect all unique triphone labels observed in training data.
  # The trainer creates one HMM per label; SIL is always included.
  RubySpeech.logger.info "  Collecting unique triphone labels from training data..."
  triphone_set = { RubySpeech::Dictionary::PronunciationDictionary::SILENCE_PHONE => true }
  training_data.each do |utt|
    utt[:phones].each { |p| triphone_set[p] = true }
  end
  phoneme_list = triphone_set.keys.sort
  RubySpeech.logger.info "  Found #{phoneme_list.length} unique triphone labels"
else
  phoneme_list = dictionary.phonemes
end

# Raise min_variance floor: prevents GMM variance collapse during EM.
#
# With min_variance=1e-4 (old default), variances collapse to ~0.01 during
# training. This makes ALL acoustic log-likelihoods ≈ +50 per frame,
# with a discriminative difference of only ±2/frame — too small for the
# decoder to distinguish correct words from wrong ones.
#
# Physics:  per-frame LL ≈ -D/2·log(2π) - 0.5·D·log(σ²) - 0.5·quad
#   σ²=0.01 → LL ≈ +54  (positive, non-discriminative)
#   σ²=0.10 → LL ≈ +9   (small positive, weakly discriminative)
#   σ²=0.30 → LL ≈ -32  (negative, properly calibrated, highly discriminative)
#
# For CMVN-normalised features (mean=0, var≈1), each Gaussian in a K=8
# mixture covers ~1/K of the distribution → expected intra-cluster σ²≈0.3.
# min_variance=0.1 prevents collapse while still allowing tight Gaussians.
effective_config = train_config.merge(am_config)
effective_config[:min_variance] = [effective_config[:min_variance].to_f, 0.1].max

trainer = RubySpeech::AcousticModel::Trainer.new(
  phoneme_list,
  effective_config,
  feature_dim: feat_dim
)

# Load monophone model for warm-start initialization (if available)
mono_phone_hmms = nil
if init_from_path
  RubySpeech.logger.info "  Loading monophone model from #{init_from_path}..."
  begin
    mono_trainer   = RubySpeech::AcousticModel::Trainer.load_model(init_from_path)
    mono_phone_hmms = mono_trainer.phone_hmms
    # Confirm these are actually monophone keys (no '-' and '+')
    n_mono = mono_phone_hmms.keys.count { |k| !k.include?('-') || !k.include?('+') }
    RubySpeech.logger.info "  Loaded #{mono_phone_hmms.size} phone models (#{n_mono} monophones)"
  rescue => e
    RubySpeech.logger.warn "  Could not load monophone model: #{e.message} — using flat-start"
    mono_phone_hmms = nil
  end
end

trained_hmms = trainer.train(
  training_data,
  num_workers:          num_workers,
  init_from_monophones: mono_phone_hmms
)

# ─── Step 5: Save Model ──────────────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 5/5] Saving trained model..."
trainer.save_model(output_dir)

RubySpeech.logger.info "\n" + "=" * 70
RubySpeech.logger.info "  Training complete!"
RubySpeech.logger.info "  Model saved to: #{output_dir}"
RubySpeech.logger.info "  Phone units trained: #{trained_hmms.keys.length}"
if use_triphones
  n_base = trained_hmms.keys.count { |k| !k.include?('-') || !k.include?('+') }
  n_tri  = trained_hmms.keys.length - n_base
  RubySpeech.logger.info "  Triphone models: #{n_tri}"
end
RubySpeech.logger.info "=" * 70
