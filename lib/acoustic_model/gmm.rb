# frozen_string_literal: true

# ============================================================================
# Gaussian Mixture Model (GMM) — with C native acceleration
# ============================================================================
#
# Hot path: log_likelihood + component_log_responsibilities are routed to
# the native C extension (gmm_native.c) when available, giving 10-30× speedup
# via AVX2 SIMD + OpenMP.  Falls back to optimized Ruby otherwise.
#
# @means_flat and @inv_variances_flat are row-major flat caches maintained
# in sync with @means and @inv_variances to avoid repeated Array#flatten
# in the scoring hot path.
# ============================================================================

require_relative '../utils/math_utils'

module RubySpeech
  module AcousticModel
    class GMM
      attr_accessor :num_components
      attr_accessor :dim
      attr_accessor :weights         # [K] log weights
      attr_accessor :means           # [K][D]
      attr_accessor :variances       # [K][D]
      attr_accessor :log_normconsts  # [K]
      attr_accessor :inv_variances   # [K][D]

      # Flat caches for native C calls (row-major: K components × D dims)
      attr_reader :means_flat
      attr_reader :inv_variances_flat

      MIN_VARIANCE = 1.0e-4

      def initialize(num_components, dim)
        @num_components = num_components
        @dim = dim
        @weights   = Array.new(num_components) { Math.log(1.0 / num_components) }
        @means     = Array.new(num_components) { Array.new(dim, 0.0) }
        @variances = Array.new(num_components) { Array.new(dim, 1.0) }
        @_comp_scores = Array.new(num_components, 0.0)
        precompute_normconsts
      end

      def initialize_from_data(data)
        return if data.empty?
        if @num_components == 1
          @means[0]     = Utils::MathUtils.mean_vector(data)
          @variances[0] = Utils::MathUtils.variance_vector(data, @means[0])
          @variances[0] = floor_variance(@variances[0])
          @weights[0]   = 0.0
        else
          chunk_size = [data.length / @num_components, 1].max
          @num_components.times do |k|
            chunk_start = k * chunk_size
            chunk_end   = [(k + 1) * chunk_size, data.length].min
            chunk = data[chunk_start...chunk_end]
            next if chunk.nil? || chunk.empty?
            @means[k]     = Utils::MathUtils.mean_vector(chunk)
            @variances[k] = Utils::MathUtils.variance_vector(chunk, @means[k])
            @variances[k] = floor_variance(@variances[k])
          end
          @weights = Array.new(@num_components) { Math.log(1.0 / @num_components) }
        end
        precompute_normconsts
      end

      # ====================================================================
      # log P(x | GMM) — THE hottest function in the system.
      # Routes to native C when extension is loaded.
      # ====================================================================
      def log_likelihood(x)
        if defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
          RubySpeech::Native.gmm_log_likelihood(
            @num_components, @dim,
            @weights, @log_normconsts,
            @means_flat, @inv_variances_flat,
            x
          )
        else
          k = 0
          nc = @num_components
          scores = @_comp_scores
          while k < nc
            scores[k] = @weights[k] + log_gaussian_fast(x, k)
            k += 1
          end
          Utils::MathUtils.log_sum_exp_buf(scores, nc)
        end
      end

      # ====================================================================
      # Per-component log-responsibilities for the EM E-step.
      # ====================================================================
      def component_log_responsibilities(x)
        if defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
          RubySpeech::Native.gmm_log_responsibilities(
            @num_components, @dim,
            @weights, @log_normconsts,
            @means_flat, @inv_variances_flat,
            x
          )
        else
          nc = @num_components
          log_probs = Array.new(nc)
          k = 0
          while k < nc
            log_probs[k] = @weights[k] + log_gaussian_fast(x, k)
            k += 1
          end
          total = Utils::MathUtils.log_sum_exp_buf(log_probs, nc)
          k = 0
          while k < nc
            log_probs[k] -= total
            k += 1
          end
          log_probs
        end
      end

      def split_gaussians
        new_k = @num_components * 2
        new_means = []
        new_variances = []
        new_weights = []
        @num_components.times do |k|
          perturbation = @variances[k].map { |v| 0.2 * Math.sqrt(v) }
          new_means << @means[k].zip(perturbation).map { |m, p| m + p }
          new_means << @means[k].zip(perturbation).map { |m, p| m - p }
          new_variances << @variances[k].dup
          new_variances << @variances[k].dup
          new_weights << (@weights[k] - Math.log(2))
          new_weights << (@weights[k] - Math.log(2))
        end
        @num_components = new_k
        @means     = new_means
        @variances = new_variances
        @weights   = new_weights
        precompute_normconsts
      end

      def to_hash
        {
          num_components: @num_components,
          dim: @dim,
          weights: @weights,
          means: @means,
          variances: @variances
        }
      end

      def self.from_hash(hash)
        gmm = new(hash[:num_components], hash[:dim])
        gmm.weights   = hash[:weights]
        gmm.means     = hash[:means]
        gmm.variances = hash[:variances]
        gmm.send(:precompute_normconsts)
        gmm
      end

      private

      def log_gaussian_fast(x, k)
        log_exp = 0.0
        means_k   = @means[k]
        inv_var_k = @inv_variances[k]
        dim = @dim
        d = 0
        while d < dim
          diff = x[d] - means_k[d]
          log_exp += diff * diff * inv_var_k[d]
          d += 1
        end
        @log_normconsts[k] - 0.5 * log_exp
      end

      # Recompute cached data whenever means/variances change.
      # Also rebuilds flat arrays for native C calls.
      def precompute_normconsts
        @log_normconsts = Array.new(@num_components) { |k|
          log_det = @variances[k].sum { |v| Math.log([v, MIN_VARIANCE].max) }
          -0.5 * (@dim * Math.log(2.0 * Math::PI) + log_det)
        }
        @inv_variances = Array.new(@num_components) { |k|
          @variances[k].map { |v| 1.0 / [v, MIN_VARIANCE].max }
        }
        # Flat row-major caches for native C (avoids flatten in hot path)
        @means_flat         = @means.flatten
        @inv_variances_flat = @inv_variances.flatten

        if @_comp_scores.nil? || @_comp_scores.length != @num_components
          @_comp_scores = Array.new(@num_components, 0.0)
        end
      end

      def floor_variance(var)
        var.map { |v| [v, MIN_VARIANCE].max }
      end
    end
  end
end
