#!/usr/bin/env ruby
# frozen_string_literal: true
$stdout.sync = true

# ============================================================================
# ASR Web Server — Vosk + Custom LM Rescoring
# ============================================================================
# Serves the web GUI and handles audio recognition via POST /recognize
# Uses raw TCPServer (Ruby stdlib, zero gems — WEBrick removed in Ruby 3.4).
#
# Usage:
#   ruby bin/asr_server.rb                    # start on port 8080
#   ruby bin/asr_server.rb --port=3000        # custom port
#   ruby bin/asr_server.rb --no-lm            # skip LM loading (faster start)
#
# Then open http://localhost:8080 in your browser
# ============================================================================

$LOAD_PATH.unshift(File.join(File.dirname(__FILE__), '..', 'lib'))
require 'ruby_speech'
require_relative '../lib/vosk/vosk_ffi'
require_relative '../lib/language_model/ngram'
require 'socket'
require 'json'
require 'fileutils'
require 'uri'
require 'tmpdir'

# ── Parameters ────────────────────────────────────────────────────────────
PORT       = 8080
N_BEST     = 10
LM_WEIGHT  = 0.8
SAMPLE_RATE = 16000

port = PORT
skip_lm = false

ARGV.each do |arg|
  case arg
  when /^--port=(\d+)/  then port = $1.to_i
  when '--no-lm'        then skip_lm = true
  end
end

# ── LM scoring ───────────────────────────────────────────────────────────
def score_with_lm(lm, text)
  words = text.strip.split
  return -100.0 if words.empty?
  total_log_prob = 0.0
  words.each_with_index do |word, i|
    context_start = [0, i - lm.order + 1].max
    context = words[context_start...i]
    log_p = lm.log_prob(word.downcase, context.map(&:downcase))
    total_log_prob += log_p
  end
  total_log_prob / words.length
end

# ============================================================================
# LOAD MODELS
# ============================================================================
puts "=" * 70
puts "  RubySpeech ASR — Web Server"
puts "=" * 70

model_path = File.expand_path('../models/vosk/vosk-model-small-en-us-0.15', __dir__)
unless File.directory?(model_path)
  puts "  ERROR: Vosk model not found at #{model_path}"
  exit 1
end

Vosk.set_log_level(-1)
puts "  Loading Vosk acoustic model..."
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
$vosk_model = Vosk::Model.new(model_path)
t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
puts "  Vosk loaded in #{(t1 - t0).round(1)}s"

$lm = nil
unless skip_lm
  lm_bin = File.expand_path('../models/trained/language/ngram.bin.lm', __dir__)
  lm_json = File.expand_path('../models/trained/language/ngram.lm', __dir__)
  if File.exist?(lm_bin)
    puts "  Loading 4-gram LM (binary)..."
    t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    $lm = RubySpeech::LanguageModel::NGram.load_binary(lm_bin)
    t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    puts "  LM loaded in #{(t1 - t0).round(1)}s: #{$lm.order}-gram, #{$lm.vocab_size} vocab"
  elsif File.exist?(lm_json)
    puts "  Loading 4-gram LM (JSON)..."
    t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    $lm = RubySpeech::LanguageModel::NGram.load(lm_json)
    t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    puts "  LM loaded in #{(t1 - t0).round(1)}s"
  else
    puts "  No LM found — rescoring disabled"
  end
end

# ============================================================================
# RECOGNIZE
# ============================================================================
def recognize_audio(audio_path, mode)
  null_dev = RUBY_PLATFORM =~ /mingw|mswin|cygwin/ ? 'NUL' : '/dev/null'
  abs_path = File.expand_path(audio_path).tr('/', '\\')
  cmd = "ffmpeg -y -i \"#{abs_path}\" -ar #{SAMPLE_RATE} -ac 1 -f s16le -acodec pcm_s16le pipe:1 2>#{null_dev}"
  pcm = IO.popen(cmd, 'rb') { |io| io.read }
  return { text: '', error: 'Failed to decode audio' } if pcm.nil? || pcm.bytesize < 100

  use_rescore = (mode == 'vosk+lm') && $lm
  rec = Vosk::Recognizer.new($vosk_model, sample_rate: SAMPLE_RATE.to_f)
  rec.set_max_alternatives(N_BEST) if use_rescore

  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  offset = 0
  while offset < pcm.bytesize
    chunk = pcm.byteslice(offset, 4000)
    rec.accept_waveform(chunk)
    offset += 4000
  end
  result = rec.final_result
  rec.free

  rescored = false
  if use_rescore && result['alternatives']
    alts = result['alternatives'].map { |a|
      { text: a['text'] || '', confidence: a['confidence'] || 0.0 }
    }.reject { |a| a[:text].strip.empty? }

    if alts.any?
      scored = alts.map { |a|
        lm_s = score_with_lm($lm, a[:text])
        a.merge(combined: (1.0 - LM_WEIGHT) * a[:confidence] + LM_WEIGHT * lm_s)
      }
      best = scored.max_by { |a| a[:combined] }
      text = best[:text]
      rescored = (text != alts.first[:text])
    else
      text = ''
    end
  else
    text = result['text'] || ''
  end

  t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  {
    text: text,
    decode_time: (t1 - t0).round(3),
    mode: mode,
    rescored: rescored,
    audio_duration: (pcm.bytesize.to_f / (SAMPLE_RATE * 2)).round(2)
  }
end

# ============================================================================
# HTTP SERVER (raw TCP, zero dependencies)
# ============================================================================
MIME_TYPES = {
  '.html' => 'text/html',
  '.css'  => 'text/css',
  '.js'   => 'application/javascript',
  '.json' => 'application/json',
  '.png'  => 'image/png',
  '.ico'  => 'image/x-icon'
}.freeze

WEB_DIR = File.expand_path('../web', __dir__)
TMP_DIR = File.join(Dir.tmpdir, 'ruby_speech_asr')
FileUtils.mkdir_p(TMP_DIR)

def send_response(client, status, content_type, body)
  header = "HTTP/1.1 #{status}\r\n" \
           "Content-Type: #{content_type}\r\n" \
           "Content-Length: #{body.bytesize}\r\n" \
           "Access-Control-Allow-Origin: *\r\n" \
           "Connection: close\r\n" \
           "\r\n"
  client.print(header)
  client.print(body)
end

def serve_file(client, path)
  file_path = File.join(WEB_DIR, path == '/' ? 'index.html' : path)
  file_path = File.join(WEB_DIR, 'index.html') unless File.exist?(file_path)

  if File.exist?(file_path)
    ext = File.extname(file_path)
    mime = MIME_TYPES[ext] || 'application/octet-stream'
    body = File.read(file_path, mode: 'rb')
    send_response(client, '200 OK', mime, body)
  else
    send_response(client, '404 Not Found', 'text/plain', 'Not Found')
  end
end

def handle_recognize(client, headers, body)
  content_type = headers['content-type'] || ''

  unless content_type.include?('multipart/form-data')
    send_response(client, '400 Bad Request', 'application/json', '{"error":"Expected multipart"}')
    return
  end

  # Extract boundary
  boundary = content_type.split('boundary=').last.strip

  # Parse multipart
  audio_data = nil
  filename = 'upload.webm'
  mode = 'vosk+lm'

  parts = body.split("--#{boundary}")
  parts.each do |part|
    if part.include?('name="audio"')
      filename = $1 if part =~ /filename="([^"]+)"/
      idx = part.index("\r\n\r\n")
      if idx
        audio_data = part[(idx + 4)..-1]
        audio_data = audio_data.chomp("\r\n") if audio_data.end_with?("\r\n")
      end
    elsif part.include?('name="mode"')
      idx = part.index("\r\n\r\n")
      if idx
        mode = part[(idx + 4)..-1].strip
        mode = mode.chomp("\r\n")
      end
    end
  end

  if audio_data && audio_data.bytesize > 100
    ext = File.extname(filename)
    ext = '.webm' if ext.empty?
    tmp_path = File.join(TMP_DIR, "audio_#{Time.now.to_i}_#{rand(10000)}#{ext}")
    File.open(tmp_path, 'wb') { |f| f.write(audio_data) }

    puts "  [#{Time.now.strftime('%H:%M:%S')}] Recognizing #{audio_data.bytesize} bytes (#{mode})..."
    result = recognize_audio(tmp_path, mode)
    puts "  [#{Time.now.strftime('%H:%M:%S')}] Result: \"#{result[:text]}\" (#{result[:decode_time]}s)"

    File.delete(tmp_path) if File.exist?(tmp_path)
    send_response(client, '200 OK', 'application/json', JSON.generate(result))
  else
    send_response(client, '200 OK', 'application/json', '{"text":"","error":"No audio"}')
  end
end

# ── Start server ──
server = TCPServer.new('0.0.0.0', port)

puts ""
puts "=" * 70
puts "  Server ready at http://localhost:#{port}"
puts "  Open this URL in your browser"
puts "  LM rescoring: #{$lm ? 'ENABLED' : 'DISABLED (use without --no-lm to enable)'}"
puts "  Press Ctrl+C to stop"
puts "=" * 70
puts ""

loop do
  client = server.accept
  Thread.new(client) do |c|
    begin
      # Read request line
      request_line = c.gets
      next unless request_line

      method, path, _ = request_line.strip.split(' ', 3)
      path = URI.decode_www_form_component(path || '/')

      # Read headers
      headers = {}
      content_length = 0
      while (line = c.gets) && line != "\r\n"
        key, val = line.strip.split(': ', 2)
        headers[key.downcase] = val if key && val
        content_length = val.to_i if key&.downcase == 'content-length'
      end

      # Read body for POST
      body = nil
      if method == 'POST' && content_length > 0
        body = c.read(content_length)
      end

      # Route
      if method == 'POST' && path == '/recognize'
        handle_recognize(c, headers, body)
      elsif method == 'GET'
        serve_file(c, path)
      else
        send_response(c, '404 Not Found', 'text/plain', 'Not Found')
      end

    rescue => e
      puts "  Connection error: #{e.message}" unless e.message.include?('closed')
    ensure
      c.close rescue nil
    end
  end
rescue Interrupt
  puts "\n  Server stopped."
  server.close
  break
end
