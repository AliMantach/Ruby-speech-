#!/usr/bin/env ruby
# frozen_string_literal: true

# ============================================================================
# extract_features.rb — Production MFCC Feature Extraction Pipeline
# ============================================================================
#
# Usage:
#   ruby bin/extract_features.rb [options]
#
# Options:
#   --dataset=librispeech|timit   Dataset to extract from (default: librispeech)
#   --max=N                       Maximum utterances to process
#   --workers=N                   Parallel workers (default: auto = CPU cores)
#   --output=DIR                  Output directory (default: data/features)
#   --dict=PATH                   Dictionary path
#   --resume                      Skip already-extracted utterances
#   --batch-size=N                Utterances per parallel batch (default: 50)
#
# Pipeline:
#   1. Load dictionary (OOV pre-check)
#   2. Load dataset metadata
#   3. Filter OOV utterances (no audio loaded yet)
#   4. Extract MFCC features in parallel batches
#   5. Save binary .feat files + manifest.json
#
# Parallelism uses Ruby Ractors (Ruby 3.1+). Each worker gets its own
# MFCC extractor instance to avoid shared state. Falls back to sequential
# processing if Ractors are unavailable.
#
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'
require 'json'
require 'fileutils'

# ─── Parse CLI ────────────────────────────────────────────────────────────────

def parse_arg(name, default = nil)
  arg = ARGV.find { |a| a.start_with?("--#{name}=") }
  arg ? arg.split('=', 2).last : default
end

def flag?(name)
  ARGV.any? { |a| a == "--#{name}" }
end

config       = RubySpeech::Configuration.new
mfcc_config  = config[:mfcc] || {}
paths        = config[:paths] || {}

dataset_type = parse_arg('dataset', 'librispeech')
max_utts     = parse_arg('max')&.to_i
num_workers  = parse_arg('workers')&.to_i
dict_path    = parse_arg('dict', paths[:dictionary_file] || 'data/dictionary/cmudict.dict')
output_dir   = parse_arg('output', paths[:features_dir] || 'data/features')
resume_mode  = flag?('resume')
batch_size   = parse_arg('batch-size', '50').to_i
no_cmvn      = flag?('no-cmvn')

# Override CMVN in mfcc_config when --no-cmvn is passed.
# Used for per-speaker CMVN workflow: extract raw features first, then
# run bin/compute_speaker_cmvn.rb to apply speaker-level normalization.
if no_cmvn
  mfcc_config = mfcc_config.merge(use_cmvn: false, cmvn_normalize_variance: false)
end

# Auto-detect worker count
if num_workers.nil?
  begin
    require 'etc'
    num_workers = [Etc.nprocessors, 8].min
  rescue
    num_workers = 4
  end
end

RubySpeech.logger.info "=" * 70
RubySpeech.logger.info "  RubySpeech Feature Extraction (Production)"
RubySpeech.logger.info "=" * 70
RubySpeech.logger.info "  Dataset:    #{dataset_type}"
RubySpeech.logger.info "  Max utts:   #{max_utts || 'all'}"
RubySpeech.logger.info "  Workers:    #{num_workers}"
RubySpeech.logger.info "  Batch size: #{batch_size}"
RubySpeech.logger.info "  Resume:     #{resume_mode}"
RubySpeech.logger.info "  CMVN:       #{no_cmvn ? 'DISABLED (raw features, for per-speaker CMVN)' : 'per-utterance'}"
RubySpeech.logger.info "  Dictionary: #{dict_path}"
RubySpeech.logger.info "  Output:     #{output_dir}"
RubySpeech.logger.info "=" * 70

# ─── Step 1: Load Dictionary ─────────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 1/5] Loading pronunciation dictionary..."

unless File.exist?(dict_path)
  RubySpeech.logger.info "  Dictionary not found. Downloading CMU dict..."
  RubySpeech::Dictionary::PronunciationDictionary.download_cmudict(dict_path)
end

dictionary = RubySpeech::Dictionary::PronunciationDictionary.new
dictionary.load(dict_path)
RubySpeech.logger.info "  Dictionary: #{dictionary.entries.size} words"

# ─── Step 2: Load Dataset Metadata ───────────────────────────────────────────
RubySpeech.logger.info "\n[Step 2/5] Loading dataset metadata..."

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

RubySpeech.logger.info "  Loaded #{utterances.length} utterance metadata entries"

# ─── Step 3: Filter OOV + Resume ─────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 3/5] Filtering utterances..."

FileUtils.mkdir_p(output_dir)

# Load existing manifest for resume mode
existing_ids = Set.new
existing_entries = []
if resume_mode
  manifest_path = File.join(output_dir, 'manifest.json')
  if File.exist?(manifest_path)
    old_manifest = JSON.parse(File.read(manifest_path), symbolize_names: true)
    old_manifest[:utterances].each do |u|
      existing_ids << u[:id]
      existing_entries << u
    end
    RubySpeech.logger.info "  Resume mode: #{existing_ids.size} already extracted"
  end
end

# Filter: OOV check + resume skip (no audio loaded yet — fast)
usable = []
skipped_oov = 0
skipped_resume = 0

utterances.each do |utt|
  if resume_mode && existing_ids.include?(utt[:id])
    skipped_resume += 1
    next
  end

  phones = dictionary.sentence_to_phones(utt[:transcript])
  if phones.nil?
    skipped_oov += 1
    next
  end

  usable << utt
end

RubySpeech.logger.info "  Usable:         #{usable.length}"
RubySpeech.logger.info "  Skipped OOV:    #{skipped_oov}"
RubySpeech.logger.info "  Skipped resume: #{skipped_resume}" if resume_mode

if usable.empty?
  RubySpeech.logger.info "  Nothing to extract."
  exit 0
end

# ─── Step 4: Parallel Feature Extraction ──────────────────────────────────────
RubySpeech.logger.info "\n[Step 4/5] Extracting MFCC features (#{num_workers} workers)..."

# Helper: save binary feature file
def save_features(path, features)
  num_frames = features.length
  dim = features.first.length

  File.open(path, 'wb') do |f|
    f.write([num_frames, dim].pack('VV'))
    features.each do |frame|
      f.write(frame.pack('E*'))
    end
  end
end

extracted = 0
errors = 0
new_entries = []
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

if num_workers > 1
  # ── Multi-process parallelism ──
  # Each worker is a separate Ruby process with its own GIL.
  # This gives TRUE CPU parallelism for MFCC extraction.
  require 'tempfile'

  worker_script = File.join(File.dirname(__FILE__), 'extract_worker.rb')
  chunks = usable.each_slice((usable.length.to_f / num_workers).ceil).to_a
  actual_workers = chunks.length

  RubySpeech.logger.info "  #{usable.length} utterances across #{actual_workers} processes"

  # Write batch files and spawn workers
  batch_files = []
  pids = []

  chunks.each_with_index do |chunk, i|
    # Write batch data to temp file
    batch_data = {
      mfcc_config: mfcc_config,
      utterances: chunk
    }
    batch_file = Tempfile.new(["batch_#{i}_", '.json'])
    batch_file.write(JSON.generate(batch_data))
    batch_file.close
    batch_files << batch_file

    # Spawn worker process — stdout captured via pipe
    result_file = Tempfile.new(["result_#{i}_", '.json'])
    result_file.close
    batch_files << result_file  # track for cleanup

    pid = Process.spawn(
      'ruby', worker_script, batch_file.path, output_dir,
      out: result_file.path,
      err: File::NULL
    )
    pids << { pid: pid, result_path: result_file.path, chunk_size: chunk.length }
  end

  # Wait for all workers and collect results
  pids.each_with_index do |worker, i|
    _pid, status = Process.wait2(worker[:pid])

    if status.success?
      begin
        raw = File.read(worker[:result_path])
        worker_results = JSON.parse(raw, symbolize_names: true)

        worker_results.each do |r|
          if r[:error]
            RubySpeech.logger.warn "  Error #{r[:id]}: #{r[:error]}"
            errors += 1
          else
            new_entries << r
            extracted += 1
          end
        end
      rescue JSON::ParserError => e
        RubySpeech.logger.warn "  Worker #{i} produced invalid output: #{e.message}"
        errors += worker[:chunk_size]
      end
    else
      RubySpeech.logger.warn "  Worker #{i} failed (exit #{status.exitstatus})"
      errors += worker[:chunk_size]
    end

    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
    rate = extracted > 0 ? extracted / elapsed : 0
    pct = ((i + 1).to_f / pids.length * 100).round(1)
    RubySpeech.logger.info "  [#{pct}%] Worker #{i + 1}/#{pids.length} done | " \
                           "#{extracted} extracted | #{rate.round(1)} utt/s"
  end

  # Cleanup temp files
  batch_files.each { |f| f.close rescue nil; f.unlink rescue nil }

else
  # ── Sequential extraction ──
  mfcc_extractor = RubySpeech::Features::MFCC.new(mfcc_config)

  usable.each_with_index do |utt, idx|
    begin
      samples = RubySpeech::DatasetLoaders::LibriSpeech.load_audio(utt[:audio_path])
      next if samples.nil? || samples.empty?

      features = mfcc_extractor.extract(samples)
      next if features.empty?

      feat_filename = "#{utt[:id]}.feat"
      feat_path = File.join(output_dir, feat_filename)
      save_features(feat_path, features)

      new_entries << {
        id: utt[:id],
        feat_file: feat_filename,
        num_frames: features.length,
        transcript: utt[:transcript],
        speaker: utt[:speaker]
      }
      extracted += 1

      if extracted % 10 == 0
        elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
        rate = extracted / elapsed
        remaining = usable.length - idx - 1
        eta = rate > 0 ? (remaining / rate).round(0) : '?'
        pct = ((idx + 1).to_f / usable.length * 100).round(1)

        RubySpeech.logger.info "  [#{pct}%] #{extracted}/#{usable.length} | " \
                               "#{rate.round(1)} utt/s | errors: #{errors} | ETA: #{eta}s"
      end
    rescue StandardError => e
      RubySpeech.logger.warn "  Error #{utt[:id]}: #{e.message}"
      errors += 1
    end
  end
end

elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0

# ─── Step 5: Save Manifest ───────────────────────────────────────────────────
RubySpeech.logger.info "\n[Step 5/5] Saving manifest..."

# Merge with existing manifest in resume mode
all_utterances = resume_mode ? existing_entries + new_entries : new_entries

manifest = {
  created_at: Time.now.iso8601,
  feature_dim: RubySpeech::Features::MFCC.new(mfcc_config).feature_dim,
  mfcc_config: mfcc_config,
  dataset: dataset_type,
  num_utterances: all_utterances.length,
  utterances: all_utterances
}

manifest_path = File.join(output_dir, 'manifest.json')
File.write(manifest_path, JSON.pretty_generate(manifest))

# ─── Summary ──────────────────────────────────────────────────────────────────
rate = extracted > 0 ? (extracted / elapsed).round(1) : 0
total_frames = new_entries.sum { |r| r[:num_frames] }

RubySpeech.logger.info "\n" + "=" * 70
RubySpeech.logger.info "  Feature extraction complete!"
RubySpeech.logger.info "-" * 70
RubySpeech.logger.info "  Extracted:       #{extracted} utterances"
RubySpeech.logger.info "  Total frames:    #{total_frames}"
RubySpeech.logger.info "  Skipped OOV:     #{skipped_oov}"
RubySpeech.logger.info "  Skipped resume:  #{skipped_resume}" if resume_mode
RubySpeech.logger.info "  Errors:          #{errors}"
RubySpeech.logger.info "-" * 70
RubySpeech.logger.info "  Time:            #{elapsed.round(1)}s"
RubySpeech.logger.info "  Throughput:      #{rate} utt/s"
RubySpeech.logger.info "  Workers:         #{num_workers}"
RubySpeech.logger.info "-" * 70
RubySpeech.logger.info "  Output dir:      #{output_dir}"
RubySpeech.logger.info "  Manifest:        #{manifest_path}"
RubySpeech.logger.info "  Total in cache:  #{all_utterances.length} utterances"
RubySpeech.logger.info "=" * 70
