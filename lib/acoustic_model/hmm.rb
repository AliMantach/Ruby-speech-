# frozen_string_literal: true

# ============================================================================
# Hidden Markov Model (HMM) for Phonemes — Pure Ruby Implementation
# ============================================================================
#
# Each phoneme (e.g., "AH", "K", "T", "SIL") is modeled as a left-to-right
# HMM with 3 emitting states:
#
#     ┌───┐    ┌───┐    ┌───┐
#     │S0 │───→│S1 │───→│S2 │───→ EXIT
#     │   │    │   │    │   │
#     └─┬─┘    └─┬─┘    └─┬─┘
#       │↺       │↺       │↺
#     self     self     self
#
# Topology rules (left-to-right):
#   - Can stay in same state (self-loop)
#   - Can move to next state (forward)
#   - CANNOT go backwards
#
# Each state has:
#   - A GMM for emission probability P(feature_vector | state)
#   - Transition probabilities to self and next state
#
# WHY 3 states?
#   Phonemes have temporal structure:
#   S0 = onset (transition into the sound)
#   S1 = middle (steady-state portion)
#   S2 = offset (transition out of the sound)
#
# ============================================================================

require_relative 'gmm'

module RubySpeech
  module AcousticModel
    class HMM
      attr_accessor :phone_name       # e.g., "AH", "K", "SIL"
      attr_accessor :num_states        # number of emitting states (typically 3)
      attr_accessor :gmms              # [num_states] — one GMM per state
      attr_accessor :log_transitions   # [num_states+1][num_states+1] — log transition matrix
                                       # Extra row/col for entry(0) and exit(num_states+1)
      attr_accessor :feature_dim       # dimensionality of feature vectors

      # Initialize HMM for a phoneme
      # @param phone_name [String] phoneme label
      # @param num_states [Integer] number of emitting states (default: 3)
      # @param num_gaussians [Integer] GMM components per state
      # @param feature_dim [Integer] MFCC feature vector dimensionality
      def initialize(phone_name, num_states: 3, num_gaussians: 1, feature_dim: 39)
        @phone_name   = phone_name
        @num_states   = num_states
        @feature_dim  = feature_dim
        @gmms         = Array.new(num_states) { GMM.new(num_gaussians, feature_dim) }
        @log_transitions = initialize_transitions
      end

      # ====================================================================
      # Transition matrix layout:
      #
      # State indices: 0..num_states-1 are emitting states
      #                num_states is the EXIT state
      #
      # For left-to-right with self-loops:
      #   P(stay in state i)    = 0.5
      #   P(move to state i+1)  = 0.5
      #   All other transitions = 0 (impossible)
      #
      # In log domain:
      #   log(0.5) ≈ -0.693
      #   log(0)   = -infinity
      # ====================================================================
      def initialize_transitions
        size = @num_states + 1  # +1 for exit state
        trans = Array.new(size) { Array.new(size, -Float::INFINITY) }

        @num_states.times do |i|
          trans[i][i]     = Math.log(0.5)  # self-loop
          trans[i][i + 1] = Math.log(0.5)  # forward
        end

        trans
      end

      # ====================================================================
      # Compute emission log-likelihood for a feature vector at a given state
      #
      # This is called by the Viterbi decoder for every (frame, state) pair.
      #
      # @param state_idx [Integer] which HMM state (0, 1, or 2)
      # @param feature [Array<Float>] MFCC feature vector
      # @return [Float] log P(feature | state)
      # ====================================================================
      def emission_log_prob(state_idx, feature)
        @gmms[state_idx].log_likelihood(feature)
      end

      # ====================================================================
      # Compute total number of frames this HMM could model
      # Minimum = num_states (one frame per state)
      # ====================================================================
      def min_duration
        @num_states
      end

      # ====================================================================
      # Get transition probability (already in log domain)
      #
      # @param from_state [Integer] source state index
      # @param to_state [Integer] destination state index
      # @return [Float] log transition probability
      # ====================================================================
      def log_transition(from_state, to_state)
        @log_transitions[from_state][to_state]
      end

      # Can transition from from_state to to_state?
      def valid_transition?(from_state, to_state)
        @log_transitions[from_state][to_state] > -Float::INFINITY
      end

      # ====================================================================
      # Forced Alignment (Viterbi for single-phoneme HMM)
      #
      # Given a sequence of feature vectors known to belong to this phoneme,
      # find the optimal state alignment:
      #   Which state generated each frame?
      #
      # Used during training to assign data to GMMs.
      #
      # @param features [Array<Array<Float>>] sequence of MFCC vectors
      # @return [Array<Integer>] state index for each frame
      # ====================================================================
      def forced_align(features)
        t = features.length
        return [] if t == 0

        # Viterbi trellis: viterbi[t][s] = best log-prob ending at frame t, state s
        viterbi   = Array.new(t) { Array.new(@num_states, -Float::INFINITY) }
        backptr   = Array.new(t) { Array.new(@num_states, 0) }

        # Initialize first frame: can only be in state 0
        viterbi[0][0] = emission_log_prob(0, features[0])

        # Fill trellis
        (1...t).each do |frame|
          @num_states.times do |s|
            # Try all valid predecessors
            best_score = -Float::INFINITY
            best_prev  = s

            @num_states.times do |prev_s|
              next unless valid_transition?(prev_s, s)
              score = viterbi[frame - 1][prev_s] + log_transition(prev_s, s)
              if score > best_score
                best_score = score
                best_prev  = prev_s
              end
            end

            viterbi[frame][s] = best_score + emission_log_prob(s, features[frame])
            backptr[frame][s] = best_prev
          end
        end

        # Find best final state (should be last state or close to it)
        best_final = viterbi[t - 1].each_with_index.max_by(&:first).last

        # Backtrace
        alignment = Array.new(t, 0)
        alignment[t - 1] = best_final
        (t - 2).downto(0) { |frame| alignment[frame] = backptr[frame + 1][alignment[frame + 1]] }

        alignment
      end

      # ====================================================================
      # Serialize / Deserialize
      # ====================================================================
      def to_hash
        {
          phone_name: @phone_name,
          num_states: @num_states,
          feature_dim: @feature_dim,
          gmms: @gmms.map(&:to_hash),
          log_transitions: @log_transitions
        }
      end

      def self.from_hash(hash)
        hmm = new(
          hash[:phone_name],
          num_states: hash[:num_states],
          num_gaussians: 1,
          feature_dim: hash[:feature_dim]
        )
        hmm.gmms = hash[:gmms].map { |g| GMM.from_hash(g) }
        hmm.log_transitions = hash[:log_transitions]
        hmm
      end
    end
  end
end
