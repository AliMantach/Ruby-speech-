#!/usr/bin/env ruby
# frozen_string_literal: true

# ============================================================================
# recognize.rb — Live speech recognition (speak → get text)
# ============================================================================
#
# Usage:
#   ruby bin/recognize.rb                        # live microphone (5-sec chunks)
#   ruby bin/recognize.rb --file=audio.flac      # recognize a file
#   ruby bin/recognize.rb --vocab=5000           # vocabulary size (default 5000)
#   ruby bin/recognize.rb --lm-weight=3.0        # LM weight (default 3.0)
#   ruby bin/recognize.rb --wip=0.1              # word insertion penalty (default 0.1)
#   ruby bin/recognize.rb --beam=5               # beam width (default 5)
#   ruby bin/recognize.rb --chunk=5              # mic chunk seconds (default 5)
#
# Prerequisites:
#   - ruby bin/train_acoustic_model.rb  (done)
#   - ruby bin/train_language_model.rb  (done)
#   - ruby bin/extract_features.rb      (done)
#   - sox installed and in PATH         (for live mic: sox -d ...)
#
# ============================================================================

$stdout.sync = true
$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))

# Load native C extension
begin
  ext_dir = File.expand_path('../ext/ruby_speech_native', __dir__)
  $LOAD_PATH.unshift(ext_dir) unless $LOAD_PATH.include?(ext_dir)
  require 'ruby_speech_native'
  RUBY_SPEECH_NATIVE = true
rescue LoadError
  RUBY_SPEECH_NATIVE = false
end

require 'ruby_speech'
require 'json'

# ─── CLI args ────────────────────────────────────────────────────────────────
def parse_arg(name, default = nil)
  arg = ARGV.find { |a| a.start_with?("--#{name}=") }
  arg ? arg.split('=', 2).last : default
end

audio_file = parse_arg('file')
vocab_size = parse_arg('vocab', '5000').to_i
lm_weight  = parse_arg('lm-weight', '5.0').to_f
wip        = parse_arg('wip', '0.1').to_f
beam_size  = parse_arg('beam', '10').to_i
chunk_secs = parse_arg('chunk', '5').to_f

# ─── Load models ─────────────────────────────────────────────────────────────
config        = RubySpeech::Configuration.new
paths         = config[:paths] || {}
mfcc_config   = config[:mfcc] || {}
am_dir        = paths[:acoustic_model_dir]  || 'models/trained/acoustic'
lm_path       = paths[:language_model_file] || 'models/trained/language/trigram.lm'
dict_path     = paths[:dictionary_file]     || 'data/dictionary/cmudict.dict'

puts "=" * 70
puts "  RubySpeech — Speech Recognition"
puts "=" * 70
puts "  Native C: #{RUBY_SPEECH_NATIVE}   LM weight: #{lm_weight}   Vocab: #{vocab_size}"
puts "=" * 70

print "[1/4] Loading acoustic model... "
am_trainer     = RubySpeech::AcousticModel::Trainer.load_model(am_dir)
acoustic_model = am_trainer.phone_hmms
puts "#{acoustic_model.size} phones"

print "[2/4] Loading language model... "
language_model = RubySpeech::LanguageModel::NGram.load(lm_path)
puts "#{language_model.vocab_size} words"

print "[3/4] Loading dictionary... "
dictionary = RubySpeech::Dictionary::PronunciationDictionary.new
dictionary.load(dict_path)
puts "#{dictionary.entries.size} entries"

# ─── Build vocabulary: top N words from LM ───────────────────────────────────
print "[4/4] Building #{vocab_size}-word vocabulary... "

raw_counts     = language_model.instance_variable_get(:@counts)
unigram_counts = raw_counts[1]   # { ["word"] => count }

top_words = unigram_counts
  .sort_by { |_k, v| -v }
  .first(vocab_size)
  .map { |k, _v| k.first.upcase }   # upcase to match dictionary

mfcc_extractor = RubySpeech::Features::MFCC.new(mfcc_config)

decoder = RubySpeech::Decoder::ViterbiDecoder.new(
  acoustic_model: acoustic_model,
  language_model: language_model,
  dictionary:     dictionary,
  vocabulary:     top_words,
  config: {
    lm_weight:              lm_weight,
    word_insertion_penalty: wip,
    beam_size:              beam_size
  }
)

puts "#{decoder.instance_variable_get(:@native_words)&.length || 0} decodable words"

unless RUBY_SPEECH_NATIVE && decoder.instance_variable_get(:@native_ready)
  puts ""
  puts "  WARNING: Native decoder not available. Decoding will be slow."
  puts "  Run: cd ext/ruby_speech_native && ruby extconf.rb && make"
  puts ""
end

puts "=" * 70

# ─── Decode helper ───────────────────────────────────────────────────────────
def decode_audio(samples, mfcc, decoder, native_ready)
  return nil if samples.nil? || samples.empty?
  features = mfcc.extract(samples)
  return nil if features.length < 10

  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  if native_ready
    result = decoder.decode_fast(features)
  else
    result = decoder.decode_greedy(features)
  end
  elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0

  [result, features.length, elapsed]
end

native_ok = RUBY_SPEECH_NATIVE && decoder.instance_variable_get(:@native_ready)

# ─── File recognition ─────────────────────────────────────────────────────────
if audio_file
  puts "\nRecognizing: #{audio_file}"
  puts "-" * 70

  samples = RubySpeech::DatasetLoaders::LibriSpeech.load_audio(audio_file)
  if samples.nil? || samples.empty?
    puts "ERROR: Could not load audio from #{audio_file}"
    puts "Make sure ffmpeg or sox is installed."
    exit 1
  end

  result, nframes, elapsed = decode_audio(samples, mfcc_extractor, decoder, native_ok)

  if result
    puts ""
    puts "  RECOGNIZED: #{result[:text].empty? ? '(silence)' : result[:text]}"
    puts ""
    puts "  Frames:     #{nframes} (~#{(nframes * 0.01).round(1)}s audio)"
    puts "  Decode time:#{elapsed.round(2)}s  " \
         "(#{nframes > 0 ? (nframes * 0.01 / elapsed).round(1) : 0}x real-time)"
    puts "=" * 70
  else
    puts "  Could not extract features from audio."
  end

# ─── Live microphone recognition ─────────────────────────────────────────────
else
  puts ""
  puts "  Listening on microphone (#{chunk_secs.to_i}-second chunks)"
  puts "  Speak clearly. Press Ctrl+C to stop."
  puts ""
  puts "  Requires sox in PATH: sox -d -t raw -e signed -b 16 -r 16000 -c 1"
  puts "=" * 70
  puts ""

  mic = RubySpeech::Audio::Microphone.new(
    sample_rate: mfcc_config[:sample_rate] || 16000
  )

  chunk_num = 0
  loop do
    begin
      print "  [Listening #{chunk_num + 1}]... "
      samples = mic.record(chunk_secs)

      if samples && samples.length > 100
        result, nframes, elapsed = decode_audio(samples, mfcc_extractor, decoder, native_ok)

        if result && !result[:text].empty?
          puts ""
          puts "  >> #{result[:text]}"
          puts "     (#{nframes} frames, #{elapsed.round(2)}s decode)"
          puts ""
        else
          puts "(no speech detected)"
        end
      else
        puts "(no audio — check microphone / sox installation)"
        puts ""
        puts "  Install sox: https://sourceforge.net/projects/sox/"
        puts "  Or use: ruby bin/recognize.rb --file=your_audio.flac"
        break
      end

      chunk_num += 1

    rescue Interrupt
      puts "\n\n  Stopped."
      break
    rescue => e
      puts "\n  Error: #{e.message}"
      puts "  #{e.backtrace.first}"
    end
  end
end
