# frozen_string_literal: true

require 'yaml'
require 'json'
require 'logger'

# ============================================================================
# RubySpeech Configuration Loader
# ============================================================================
# Reads config/default.yml and provides typed access to all parameters.
# Every module in the project reads its parameters from here.
# ============================================================================

module RubySpeech
  class Configuration
    attr_reader :data

    def initialize(config_path = nil)
      config_path ||= File.join(File.dirname(__FILE__), '..', 'config', 'default.yml')
      @data = deep_symbolize(YAML.safe_load(File.read(config_path), permitted_classes: [Symbol]))
    end

    # Access nested config: config[:mfcc][:num_cepstra]
    def [](key)
      @data[key]
    end

    # Pretty print all settings
    def to_s
      JSON.pretty_generate(@data)
    end

    # Merge overrides: config.merge(mfcc: { num_cepstra: 20 })
    def merge(overrides)
      @data = deep_merge(@data, deep_symbolize(overrides))
      self
    end

    private

    def deep_symbolize(obj)
      case obj
      when Hash
        obj.each_with_object({}) { |(k, v), h| h[k.to_sym] = deep_symbolize(v) }
      when Array
        obj.map { |v| deep_symbolize(v) }
      else
        obj
      end
    end

    def deep_merge(base, override)
      base.merge(override) do |_key, old_val, new_val|
        if old_val.is_a?(Hash) && new_val.is_a?(Hash)
          deep_merge(old_val, new_val)
        else
          new_val
        end
      end
    end
  end

  # Global logger
  def self.logger
    @logger ||= Logger.new($stdout).tap do |log|
      log.level = Logger::INFO
      log.formatter = proc { |severity, time, _prog, msg|
        "[#{time.strftime('%H:%M:%S')}] #{severity}: #{msg}\n"
      }
    end
  end
end
