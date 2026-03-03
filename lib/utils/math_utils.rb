# frozen_string_literal: true

# ============================================================================
# Math Utilities
# ============================================================================
# Shared math operations used across the project:
# - Log-sum-exp (for numerical stability in log-domain arithmetic)
# - Log-add (add two log-probabilities)
# ============================================================================

module RubySpeech
  module Utils
    module MathUtils
      # Log-sum-exp: numerically stable way to compute log(sum(exp(values)))
      # Used everywhere we need to add probabilities in log domain
      #
      # Without this trick, exp() would overflow/underflow for large/small values
      #
      # @param values [Array<Float>] array of log-probabilities
      # @return [Float] log(sum(exp(values)))
      def self.log_sum_exp(values)
        return -Float::INFINITY if values.empty?
        max_val = values.max
        return -Float::INFINITY if max_val == -Float::INFINITY
        max_val + Math.log(values.sum { |v| Math.exp(v - max_val) })
      end

      # Buffer-based log_sum_exp — avoids creating a new array
      # Uses first `n` elements of pre-allocated buffer
      # @param buf [Array<Float>] pre-allocated buffer with values
      # @param n [Integer] number of elements to use
      # @return [Float] log(sum(exp(buf[0...n])))
      def self.log_sum_exp_buf(buf, n)
        return -Float::INFINITY if n == 0
        # Find max
        max_val = buf[0]
        i = 1
        while i < n
          max_val = buf[i] if buf[i] > max_val
          i += 1
        end
        return -Float::INFINITY if max_val == -Float::INFINITY
        # Sum exp(v - max)
        sum = 0.0
        i = 0
        while i < n
          sum += Math.exp(buf[i] - max_val)
          i += 1
        end
        max_val + Math.log(sum)
      end

      # Add two log-probabilities: log(exp(a) + exp(b))
      # @param a [Float] log-probability
      # @param b [Float] log-probability
      # @return [Float] log(exp(a) + exp(b))
      def self.log_add(a, b)
        return b if a == -Float::INFINITY
        return a if b == -Float::INFINITY
        if a > b
          a + Math.log(1.0 + Math.exp(b - a))
        else
          b + Math.log(1.0 + Math.exp(a - b))
        end
      end

      # Compute mean of an array of vectors (each vector is an Array<Float>)
      # @param vectors [Array<Array<Float>>]
      # @return [Array<Float>] element-wise mean
      def self.mean_vector(vectors)
        return nil if vectors.empty?
        dim = vectors.first.length
        n = vectors.length
        sum = Array.new(dim, 0.0)
        vi = 0
        while vi < n
          v = vectors[vi]
          d = 0
          while d < dim
            sum[d] += v[d]
            d += 1
          end
          vi += 1
        end
        inv_n = 1.0 / n
        d = 0
        while d < dim
          sum[d] *= inv_n
          d += 1
        end
        sum
      end

      # Compute variance of an array of vectors given their mean
      # @param vectors [Array<Array<Float>>]
      # @param mean [Array<Float>]
      # @return [Array<Float>] element-wise variance (diagonal covariance)
      def self.variance_vector(vectors, mean)
        return nil if vectors.empty?
        dim = mean.length
        n = vectors.length
        sum_sq = Array.new(dim, 0.0)
        vi = 0
        while vi < n
          v = vectors[vi]
          d = 0
          while d < dim
            diff = v[d] - mean[d]
            sum_sq[d] += diff * diff
            d += 1
          end
          vi += 1
        end
        inv_n = 1.0 / n
        d = 0
        while d < dim
          sum_sq[d] *= inv_n
          d += 1
        end
        sum_sq
      end
    end
  end
end
