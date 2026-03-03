# frozen_string_literal: true

# ============================================================================
# Acoustic Model Trainer — Baum-Welch / EM Algorithm
# ============================================================================
#
# Trains GMM-HMM acoustic models from aligned audio data.
#
# TRAINING PIPELINE:
#   1. Load dataset (audio files + transcriptions)
#   2. Extract MFCC features from all audio
#   3. Convert transcriptions → phoneme sequences using dictionary
#   4. Flat-start initialization: all phoneme HMMs start identical
#   5. EM loop (multiple iterations):
#      a. E-step: Force-align features to HMM states (Viterbi alignment)
#      b. M-step: Re-estimate GMM parameters from aligned data
#   6. Gaussian splitting: gradually increase mixture components
#   7. Save trained model
#
# This implements "embedded training" — the standard approach where HMMs
# for all phonemes in an utterance are concatenated and trained jointly.
#
# ============================================================================

require_relative 'gmm'
require_relative 'hmm'
require_relative '../utils/math_utils'

module RubySpeech
  module AcousticModel
    class Trainer
      attr_reader :phone_hmms       # Hash: phone_name → HMM
      attr_reader :config           # training configuration
      attr_reader :feature_dim      # MFCC feature vector dimensionality

      # @param phoneme_list [Array<String>] list of all phonemes (e.g., from CMU dict)
      # @param config [Hash] training config from default.yml[:training] + [:acoustic_model]
      # @param feature_dim [Integer] MFCC dimensionality (default 39)
      def initialize(phoneme_list, config = {}, feature_dim: 39)
        @feature_dim = feature_dim
        @config = {
          num_iterations: 10,
          convergence_threshold: 0.001,
          num_states_per_phone: 3,
          num_gaussians: 8,
          min_variance: 1.0e-4,
          num_gaussians_schedule: [
            { iteration: 1, gaussians: 1 },
            { iteration: 3, gaussians: 2 },
            { iteration: 5, gaussians: 4 },
            { iteration: 7, gaussians: 8 }
          ]
        }.merge(config)

        # Create initial HMMs for each phoneme (single Gaussian, flat start)
        @phone_hmms = {}
        phoneme_list.each do |phone|
          @phone_hmms[phone] = HMM.new(
            phone,
            num_states:    @config[:num_states_per_phone],
            num_gaussians: 1,
            feature_dim:   feature_dim
          )
        end

        @prev_total_log_likelihood = -Float::INFINITY
      end

      # ====================================================================
      # MAIN TRAINING ENTRY POINT
      #
      # @param training_data [Array<Hash>] array of training utterances:
      #   [
      #     { features: [[f1...f39], ...], phones: ["SIL", "G", "OW", "SIL"] },
      #     ...
      #   ]
      #   - features: MFCC feature vectors for the utterance
      #   - phones: phoneme sequence from dictionary lookup of transcription
      #
      # @return [Hash] trained phone_hmms
      # ====================================================================
      def train(training_data, num_workers: 1, temp_dir: nil, init_from_monophones: nil, boost_silence: nil)
        @boost_silence = boost_silence  # e.g. 1.25 — Kaldi-style silence boosting
        RubySpeech.logger.info "Starting acoustic model training with #{training_data.length} utterances"
        RubySpeech.logger.info "Phoneme inventory: #{@phone_hmms.keys.length} phones"
        RubySpeech.logger.info "Feature dimensionality: #{@feature_dim}"
        RubySpeech.logger.info "Silence boost: #{boost_silence}x" if boost_silence
        RubySpeech.logger.info "Parallelism: #{num_workers} worker(s)" if num_workers > 1

        # Set up temp directory for parallel mode
        if num_workers > 1
          temp_dir ||= File.join('data', 'tmp', 'em_workers')
          require 'fileutils'
          FileUtils.mkdir_p(temp_dir)
        end

        # Step 1: Initialization
        # If a trained monophone model is supplied, warm-start triphone models
        # from center-phone parameters (much faster convergence than flat-start).
        # Otherwise fall back to the standard flat-start.
        if init_from_monophones && !init_from_monophones.empty?
          initialize_from_monophones(init_from_monophones)
        else
          flat_start_init(training_data)
        end

        num_iterations = @config[:num_iterations]
        schedule = @config[:num_gaussians_schedule] || []

        num_iterations.times do |iter|
          iteration = iter + 1
          RubySpeech.logger.info "=== Training Iteration #{iteration}/#{num_iterations} ==="

          # Check if we need to split Gaussians at this iteration
          schedule_entry = schedule.find { |s|
            s_iter = s.is_a?(Hash) ? (s[:iteration] || s["iteration"]) : nil
            s_iter == iteration
          }
          if schedule_entry
            target_gaussians = schedule_entry.is_a?(Hash) ? (schedule_entry[:gaussians] || schedule_entry["gaussians"]) : nil
            if target_gaussians
              split_to_target(target_gaussians)
              RubySpeech.logger.info "  Split Gaussians → #{target_gaussians} components per state"
            end
          end

          # EM iteration (sequential or parallel)
          if num_workers > 1
            total_log_likelihood = parallel_em_iteration(training_data, num_workers: num_workers, temp_dir: temp_dir)
          else
            total_log_likelihood = em_iteration(training_data)
          end

          # Check convergence using relative improvement
          improvement = total_log_likelihood - @prev_total_log_likelihood
          rel_improvement = @prev_total_log_likelihood.finite? && @prev_total_log_likelihood != 0 ?
            (improvement.abs / @prev_total_log_likelihood.abs) : Float::INFINITY
          RubySpeech.logger.info "  Total log-likelihood: #{total_log_likelihood.round(2)}"
          RubySpeech.logger.info "  Improvement: #{improvement.round(4)} (relative: #{(rel_improvement * 100).round(4)}%)"

          # Only converge after minimum iterations and with relative threshold
          min_iters = @config[:min_iterations] || 3
          if rel_improvement < 1.0e-5 && iteration > min_iters
            RubySpeech.logger.info "  Converged! Stopping early."
            break
          end

          @prev_total_log_likelihood = total_log_likelihood
        end

        RubySpeech.logger.info "Training complete."
        @phone_hmms
      end

      # ====================================================================
      # Save trained model to directory
      # @param dir [String] output directory path
      # ====================================================================
      def save_model(dir)
        require 'json'
        require 'fileutils'
        FileUtils.mkdir_p(dir)

        model_data = {
          feature_dim: @feature_dim,
          phones: @phone_hmms.transform_values(&:to_hash)
        }

        # Sanitize Infinity/-Infinity/NaN for JSON compatibility
        json_str = JSON.pretty_generate(sanitize_for_json(model_data))
        File.write(File.join(dir, 'acoustic_model.json'), json_str)
        RubySpeech.logger.info "Model saved to #{dir}/acoustic_model.json"
      end

      # ====================================================================
      # Load trained model from directory
      # ====================================================================
      def self.load_model(dir)
        require 'json'
        data = JSON.parse(File.read(File.join(dir, 'acoustic_model.json')), symbolize_names: true)

        phone_hmms = {}
        data[:phones].each do |phone_name, hmm_hash|
          phone_hmms[phone_name.to_s] = HMM.from_hash(hmm_hash)
        end

        trainer = allocate
        trainer.instance_variable_set(:@phone_hmms, phone_hmms)
        trainer.instance_variable_set(:@feature_dim, data[:feature_dim])
        trainer
      end

      private

      # Load a binary .feat file from disk (same format as FeatureCache)
      def load_feat_file(path)
        return nil if path.nil? || !File.exist?(path)
        data = File.binread(path)
        num_frames, dim = data[0, 8].unpack('VV')
        raw = data[8, num_frames * dim * 8].unpack('E*')
        Array.new(num_frames) { |i| raw[i * dim, dim] }
      end

      # ====================================================================
      # Monophone-Warm-Start Initialization (for triphone training)
      #
      # Instead of starting from global mean/variance, each triphone HMM is
      # initialised from its center phone's trained monophone parameters.
      #
      # WHY: The monophone model has already converged to good phone-specific
      # distributions. Using it as a starting point for triphone training
      # means we can skip the split schedule (already at full G count) and
      # converge in ~10 EM iterations rather than 25-30.
      #
      # Any triphone whose center phone is not in mono_hmms falls back to
      # flat-start using the SIL model (safest universal fallback).
      #
      # @param mono_hmms [Hash] phone_name → HMM  (the trained monophone model)
      # ====================================================================
      def initialize_from_monophones(mono_hmms)
        RubySpeech.logger.info "Warm-starting triphone models from monophone model..."

        # Determine the best fallback HMM (SIL is usually well-trained)
        fallback_hmm = mono_hmms['SIL'] || mono_hmms.values.first

        initialized   = 0
        fallback_used = 0

        @phone_hmms.each do |label, hmm|
          # Extract center phone: "SIL-AH+B" → "AH"; "SIL" → "SIL"
          center = if label.include?('-') && label.include?('+')
                     label.match(/\A.+-(.+)\+.+\z/)&.[](1) || label
                   else
                     label
                   end

          src_hmm = mono_hmms[center] || fallback_hmm
          unless src_hmm
            fallback_used += 1
            next
          end

          # Copy each state's GMM — grow the target GMM to match source's K
          hmm.gmms.each_with_index do |gmm, si|
            src_gmm = src_hmm.gmms[si % src_hmm.gmms.length]
            k_src   = src_gmm.num_components

            # Resize arrays to match source GMM component count
            gmm.instance_variable_set(:@num_components, k_src)
            gmm.instance_variable_set(:@weights,    src_gmm.weights.map(&:dup))
            gmm.instance_variable_set(:@means,      src_gmm.means.map(&:dup))
            gmm.instance_variable_set(:@variances,  src_gmm.variances.map(&:dup))
            gmm.instance_variable_set(:@_comp_scores, Array.new(k_src, 0.0))

            # Force-floor variances to new min_variance before re-computing
            min_var = @config[:min_variance] || 1.0e-4
            gmm.variances.each do |var_vec|
              var_vec.map! { |v| [v, min_var].max }
            end

            gmm.send(:precompute_normconsts)
          end

          # Copy transition probabilities
          hmm.log_transitions = src_hmm.log_transitions.map { |row| row.dup }

          initialized += 1
        end

        RubySpeech.logger.info "  Initialized #{initialized} models from monophone params"
        RubySpeech.logger.info "  Fallback-initialized: #{fallback_used}" if fallback_used > 0
      end

      # ====================================================================
      # Flat-Start Initialization
      #
      # Compute GLOBAL mean and variance across ALL training features.
      # Initialize every HMM state with the SAME Gaussian (global stats).
      #
      # WHY: We don't know which frames belong to which phoneme yet.
      # Starting from global statistics and iteratively refining is the
      # standard "flat start" approach used by HTK and Kaldi.
      # ====================================================================
      def flat_start_init(training_data)
        RubySpeech.logger.info "Flat-start initialization..."

        # Collect a sample of all feature vectors (limit for memory).
        # Supports both in-memory features (utt[:features]) and
        # path-only training data (utt[:feat_path]) loaded lazily from disk.
        all_features = []
        training_data.each do |utt|
          frames = utt[:features] || load_feat_file(utt[:feat_path])
          next if frames.nil? || frames.empty?
          all_features.concat(frames)
          break if all_features.length > 100_000  # cap for memory
        end

        return if all_features.empty?

        global_mean = Utils::MathUtils.mean_vector(all_features)
        global_var  = Utils::MathUtils.variance_vector(all_features, global_mean)
        global_var  = global_var.map { |v| [v, @config[:min_variance]].max }

        # Set all HMM states to the global Gaussian
        @phone_hmms.each_value do |hmm|
          hmm.gmms.each do |gmm|
            gmm.means[0]     = global_mean.dup
            gmm.variances[0] = global_var.dup
            gmm.weights[0]   = 0.0  # log(1.0)
            gmm.send(:precompute_normconsts)
          end
        end

        RubySpeech.logger.info "  Global mean/variance computed from #{all_features.length} frames"
      end

      # ====================================================================
      # Single EM Iteration (Embedded Training)
      #
      # For each utterance:
      #   1. Concatenate phoneme HMMs into a composite HMM
      #   2. Viterbi align features to states
      #   3. Accumulate statistics for each phoneme's GMM states
      # Then update all GMM parameters from accumulated stats.
      # ====================================================================
      def em_iteration(training_data)
        # Initialize accumulators for each phoneme, state, and Gaussian component
        accumulators = init_accumulators

        total_log_likelihood = 0.0
        utterance_count = 0
        num_utts = training_data.length
        t0 = Time.now

        ui = 0
        while ui < num_utts
          utt = training_data[ui]
          ui += 1
          features = utt[:features]
          phones   = utt[:phones]
          next if features.nil? || features.empty? || phones.nil? || phones.empty?

          # E-step: Viterbi alignment of features to phoneme states
          alignment, utt_log_likelihood = embedded_viterbi_align(features, phones)
          next if alignment.nil?

          total_log_likelihood += utt_log_likelihood
          utterance_count += 1

          # Accumulate statistics from this alignment
          accumulate_stats(accumulators, features, phones, alignment)

          # Progress reporting every 100 utterances
          if utterance_count % 100 == 0
            elapsed = Time.now - t0
            rate = utterance_count / elapsed
            RubySpeech.logger.info "    #{utterance_count}/#{num_utts} utterances (#{rate.round(1)} utt/s)"
          end
        end

        # M-step: Update GMM parameters from accumulated statistics
        update_parameters(accumulators)

        elapsed = Time.now - t0
        rate = utterance_count / [elapsed, 0.001].max
        RubySpeech.logger.info "  Processed #{utterance_count}/#{num_utts} utterances in #{elapsed.round(1)}s (#{rate.round(1)} utt/s)"
        total_log_likelihood
      end

      # ====================================================================
      # Parallel EM Iteration — subprocess-based parallelism
      #
      # Splits utterances across N worker subprocesses. Each worker:
      #   1. Loads the current model snapshot
      #   2. Runs Viterbi alignment + stat accumulation on its chunk
      #   3. Returns partial accumulators via stdout (JSON)
      #
      # Main process merges accumulators and runs M-step.
      #
      # This bypasses Ruby's GIL for true CPU parallelism.
      # ====================================================================
      def parallel_em_iteration(training_data, num_workers:, temp_dir:)
        require 'json'
        require 'fileutils'

        num_utts = training_data.length
        t0 = Time.now

        # Save current model snapshot for workers
        FileUtils.mkdir_p(temp_dir)
        model_snapshot = File.join(temp_dir, 'model_snapshot.json')
        save_model_snapshot(model_snapshot)

        # Split utterances into chunks
        chunk_size = (num_utts.to_f / num_workers).ceil
        chunks = training_data.each_slice(chunk_size).to_a

        # Launch workers
        workers = []
        worker_script = File.join(File.dirname(__FILE__), '..', '..', 'bin', 'em_worker.rb')

        chunks.each_with_index do |chunk, wi|
          # Send only feat_path + phones — NOT full feature arrays.
          # With 17K+ utterances, sending features would be ~133 MB of JSON per
          # worker. Workers load binary .feat files directly from disk instead.
          chunk_refs = chunk.map { |utt| { feat_path: utt[:feat_path], phones: utt[:phones] } }
          spec = {
            model_path: model_snapshot,
            utterances: chunk_refs,
            config: @config,
            boost_silence: @boost_silence
          }
          spec_json = JSON.generate(sanitize_for_json(spec))

          # Launch subprocess
          stdin_r, stdin_w = IO.pipe
          stdout_r, stdout_w = IO.pipe
          pid = Process.spawn(
            RbConfig.ruby, worker_script,
            in: stdin_r, out: stdout_w, err: $stderr
          )
          stdin_r.close
          stdout_w.close

          # Write spec to stdin (async via thread to avoid deadlock on large input)
          writer = Thread.new do
            stdin_w.write(spec_json)
            stdin_w.close
          end

          workers << { pid: pid, stdout: stdout_r, writer: writer, chunk_size: chunk.length, index: wi }
        end

        RubySpeech.logger.info "  Launched #{workers.length} workers for #{num_utts} utterances"

        # Collect results
        accumulators = init_accumulators
        total_log_likelihood = 0.0
        total_utterance_count = 0

        workers.each do |w|
          w[:writer].join  # Ensure writing is done
          output = w[:stdout].read
          w[:stdout].close
          Process.wait(w[:pid])

          if $?.success? && !output.empty?
            result = JSON.parse(output, symbolize_names: true)
            total_log_likelihood += result[:total_log_likelihood]
            total_utterance_count += result[:utterance_count]

            # Merge partial accumulators
            merge_accumulators(accumulators, result[:accumulators])
            RubySpeech.logger.info "    Worker #{w[:index]}: #{result[:utterance_count]}/#{w[:chunk_size]} utterances"
          else
            RubySpeech.logger.warn "    Worker #{w[:index]} failed (exit: #{$?.exitstatus})"
          end
        end

        # M-step: update parameters from merged accumulators
        update_parameters(accumulators)

        # Clean up snapshot
        File.delete(model_snapshot) if File.exist?(model_snapshot)

        elapsed = Time.now - t0
        rate = total_utterance_count / [elapsed, 0.001].max
        RubySpeech.logger.info "  Processed #{total_utterance_count}/#{num_utts} utterances in #{elapsed.round(1)}s (#{rate.round(1)} utt/s, #{workers.length} workers)"
        total_log_likelihood
      end

      # Save model snapshot for workers (without full save_model overhead)
      def save_model_snapshot(path)
        require 'json'
        model_data = {
          feature_dim: @feature_dim,
          phones: @phone_hmms.transform_values(&:to_hash)
        }
        json_str = JSON.generate(sanitize_for_json(model_data))
        File.write(path, json_str)
      end

      # Merge partial accumulators from a worker into main accumulators
      def merge_accumulators(main_acc, partial_acc)
        partial_acc.each do |phone, states|
          phone_s = phone.to_s
          next unless main_acc[phone_s]

          states.each_with_index do |state_acc, si|
            next unless main_acc[phone_s][si]
            main = main_acc[phone_s][si]

            counts = state_acc[:count]
            means = state_acc[:mean_sum]
            vars = state_acc[:var_sum]

            next unless counts

            k = 0
            nc = counts.length
            while k < nc
              main[:count][k] += counts[k]

              if means[k] && main[:mean_sum][k]
                d = 0
                dim = means[k].length
                while d < dim
                  main[:mean_sum][k][d] += means[k][d]
                  main[:var_sum][k][d]  += vars[k][d]
                  d += 1
                end
              end
              k += 1
            end
          end
        end
      end

      # ====================================================================
      # Embedded Viterbi Alignment
      #
      # Routes to native C when extension is loaded (10-30× faster).
      # Falls back to optimized Ruby when native is unavailable.
      # ====================================================================
      def embedded_viterbi_align(features, phones)
        num_frames = features.length
        spp = @config[:num_states_per_phone]
        num_phones = phones.length

        return nil, 0.0 if num_frames < num_phones

        # ── Native C fast path ─────────────────────────────────────────────
        if defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
          return embedded_viterbi_align_native(features, phones, num_frames, spp)
        end

        # Build composite state arrays (flat, no Hashes)
        # cs_phone_idx[j] = phone index for composite state j
        # cs_state_idx[j] = state index within phone for composite state j
        # cs_hmm[j]       = HMM object for phone
        total_states = 0
        cs_phone_idx = []
        cs_state_idx = []
        cs_hmm = []

        pi = 0
        while pi < num_phones
          phone = phones[pi]
          hmm = @phone_hmms[phone]
          if hmm
            si = 0
            while si < spp
              cs_phone_idx << pi
              cs_state_idx << si
              cs_hmm << hmm
              total_states += 1
              si += 1
            end
          end
          pi += 1
        end

        return nil, 0.0 if total_states == 0

        # Pre-compute transition log-probs for each composite state
        # self_trans[j] = log P(stay in j)
        # fwd_trans[j]  = log P(j-1 → j) — forward within phone or cross-phone
        neg_inf = -Float::INFINITY
        self_trans = Array.new(total_states, neg_inf)
        fwd_trans  = Array.new(total_states, neg_inf)
        fwd_from   = Array.new(total_states, -1)  # which state the fwd comes from

        j = 0
        while j < total_states
          hmm_j = cs_hmm[j]
          si_j  = cs_state_idx[j]
          pi_j  = cs_phone_idx[j]

          # Self-loop
          self_trans[j] = hmm_j.log_transition(si_j, si_j)

          # Forward transition
          if si_j > 0 && j > 0 && cs_phone_idx[j - 1] == pi_j
            # Within same phone: previous state → this state
            fwd_trans[j] = hmm_j.log_transition(si_j - 1, si_j)
            fwd_from[j] = j - 1
          elsif si_j == 0 && pi_j > 0 && j > 0
            prev_j = j - 1
            if cs_phone_idx[prev_j] == pi_j - 1 && cs_state_idx[prev_j] == spp - 1
              # Cross-phone: last state of prev phone → first state of this phone
              prev_hmm = cs_hmm[prev_j]
              fwd_trans[j] = prev_hmm.log_transition(spp - 1, spp)
              fwd_from[j] = prev_j
            end
          end
          j += 1
        end

        # Viterbi trellis — flat 2D arrays
        viterbi = Array.new(num_frames) { Array.new(total_states, neg_inf) }
        backptr = Array.new(num_frames) { Array.new(total_states, -1) }

        # Initialize: first frame can only be in first state
        viterbi[0][0] = cs_hmm[0].emission_log_prob(cs_state_idx[0], features[0])

        # Fill trellis
        t = 1
        while t < num_frames
          vit_prev = viterbi[t - 1]
          vit_cur  = viterbi[t]
          bp_cur   = backptr[t]
          feat_t   = features[t]

          j = 0
          while j < total_states
            # Self-loop: j → j
            best_score = vit_prev[j] + self_trans[j]
            best_prev  = j

            # Forward transition (predecessor → j)
            from_j = fwd_from[j]
            if from_j >= 0
              score = vit_prev[from_j] + fwd_trans[j]
              if score > best_score
                best_score = score
                best_prev  = from_j
              end
            end

            # Emission probability
            vit_cur[j] = best_score + cs_hmm[j].emission_log_prob(cs_state_idx[j], feat_t)
            bp_cur[j]  = best_prev

            j += 1
          end
          t += 1
        end

        # Find best final state
        best_final_score = neg_inf
        best_final_state = total_states - 1
        last_vit = viterbi[num_frames - 1]
        s = 0
        while s < total_states
          if last_vit[s] > best_final_score
            best_final_score = last_vit[s]
            best_final_state = s
          end
          s += 1
        end

        # Backtrace
        state_path = Array.new(num_frames, 0)
        state_path[num_frames - 1] = best_final_state
        t = num_frames - 2
        while t >= 0
          prev = backptr[t + 1][state_path[t + 1]]
          state_path[t] = prev >= 0 ? prev : 0
          t -= 1
        end

        # Convert composite state indices to [phone_idx, state_idx] pairs
        alignment = Array.new(num_frames)
        t = 0
        while t < num_frames
          s = state_path[t]
          s = total_states - 1 if s >= total_states
          alignment[t] = [cs_phone_idx[s], cs_state_idx[s]]
          t += 1
        end

        [alignment, best_final_score]
      end

      # ====================================================================
      # Initialize per-phone, per-state, per-Gaussian accumulators
      # ====================================================================
      def init_accumulators
        acc = {}
        @phone_hmms.each do |phone, hmm|
          acc[phone] = hmm.gmms.map { |gmm|
            {
              count: Array.new(gmm.num_components, 0.0),
              mean_sum: Array.new(gmm.num_components) { Array.new(@feature_dim, 0.0) },
              var_sum: Array.new(gmm.num_components) { Array.new(@feature_dim, 0.0) }
            }
          }
        end
        acc
      end

      # ====================================================================
      # Accumulate statistics from one utterance's alignment (Optimized)
      #
      # Uses while loops and caches array references to avoid repeated
      # Hash lookups and method dispatch in the inner loop.
      # ====================================================================
      def accumulate_stats(accumulators, features, phones, alignment)
        num_frames = alignment.length
        feature_dim = @feature_dim
        fi = 0
        while fi < num_frames
          phone_idx, state_idx = alignment[fi]
          phone = phones[phone_idx]
          fi += 1
          next unless phone

          hmm = @phone_hmms[phone]
          next unless hmm

          gmm = hmm.gmms[state_idx]
          feature = features[fi - 1]
          acc = accumulators[phone][state_idx]
          acc_count = acc[:count]
          acc_mean = acc[:mean_sum]
          acc_var = acc[:var_sum]

          # Compute responsibilities (soft assignment to Gaussian components)
          log_resps = gmm.component_log_responsibilities(feature)

          # Kaldi-style silence boosting: scale up SIL responsibilities
          sil_boost = (@boost_silence && phone == 'SIL') ? @boost_silence : nil

          nc = gmm.num_components
          k = 0
          while k < nc
            resp = Math.exp(log_resps[k])
            resp *= sil_boost if sil_boost
            acc_count[k] += resp

            mean_k = acc_mean[k]
            var_k  = acc_var[k]
            d = 0
            while d < feature_dim
              fd = feature[d]
              rfd = resp * fd
              mean_k[d] += rfd
              var_k[d]  += rfd * fd
              d += 1
            end
            k += 1
          end
        end
      end

      # ====================================================================
      # M-Step: Update GMM parameters from accumulated statistics
      #
      # New mean:     μ_k = Σ(γ_k * x) / Σ(γ_k)
      # New variance: σ²_k = Σ(γ_k * x²) / Σ(γ_k) - μ_k²
      # New weight:   w_k = Σ(γ_k) / Σ_all(γ)
      # ====================================================================
      def update_parameters(accumulators)
        min_var = @config[:min_variance] || 1.0e-4
        feature_dim = @feature_dim

        @phone_hmms.each do |phone, hmm|
          num_states = hmm.gmms.length
          si = 0
          while si < num_states
            gmm = hmm.gmms[si]
            acc = accumulators[phone][si]
            acc_count = acc[:count]
            acc_mean = acc[:mean_sum]
            acc_var = acc[:var_sum]

            total_count = 0.0
            nc = gmm.num_components
            k = 0
            while k < nc
              total_count += acc_count[k]
              k += 1
            end

            si += 1
            next if total_count < 1.0  # Not enough data for this state

            k = 0
            while k < nc
              count = acc_count[k]
              if count >= 0.01
                inv_count = 1.0 / count
                means_k = gmm.means[k]
                vars_k  = gmm.variances[k]
                mean_sum_k = acc_mean[k]
                var_sum_k  = acc_var[k]

                # Update means and variances in one pass
                d = 0
                while d < feature_dim
                  new_mean = mean_sum_k[d] * inv_count
                  means_k[d] = new_mean
                  new_var = var_sum_k[d] * inv_count - new_mean * new_mean
                  vars_k[d] = new_var > min_var ? new_var : min_var
                  d += 1
                end

                # Update weights
                gmm.weights[k] = Math.log(count / total_count)
              end
              k += 1
            end

            gmm.send(:precompute_normconsts)
          end
        end
      end

      # ====================================================================
      # Split Gaussians to reach target number of components
      # ====================================================================
      def split_to_target(target)
        @phone_hmms.each_value do |hmm|
          hmm.gmms.each do |gmm|
            while gmm.num_components < target
              gmm.split_gaussians
            end
          end
        end
      end

      # ====================================================================
      # Native C Viterbi alignment
      #
      # Serializes phone HMM data to the flat-array format expected by
      # viterbi_native.c, calls Native.embedded_viterbi_align, and
      # converts the integer index arrays back into Ruby alignment format.
      # ====================================================================
      def embedded_viterbi_align_native(features, phones, num_frames, spp)
        num_phones = phones.length
        hmm_flat = []
        hmm_offsets = []

        phones.each do |phone|
          hmm = @phone_hmms[phone]
          return nil, 0.0 unless hmm

          hmm_offsets << hmm_flat.length

          # Encode spp GMM blocks
          hmm.gmms.each do |gmm|
            k_comp = gmm.num_components
            hmm_flat << k_comp.to_f
            hmm_flat.concat(gmm.weights)
            hmm_flat.concat(gmm.log_normconsts)
            # means: k_comp × D row-major (already cached as means_flat)
            hmm_flat.concat(gmm.means_flat)
            # inv_variances: k_comp × D row-major
            hmm_flat.concat(gmm.inv_variances_flat)
          end

          # Transition matrix: (spp+1)^2 log-probs (row-major)
          hmm.log_transitions.each { |row| hmm_flat.concat(row) }
        end

        # Flatten features to row-major [T × D]
        features_flat = features.flatten

        result = RubySpeech::Native.embedded_viterbi_align(
          features_flat, num_frames, @feature_dim,
          hmm_flat, hmm_offsets, num_phones, spp
        )

        phone_idx_arr = result[0]
        state_idx_arr = result[1]
        log_lik       = result[2]

        return nil, 0.0 if log_lik <= -1.0e300

        # Build alignment as [[phone_idx, state_idx], ...] per frame
        alignment = Array.new(num_frames) { |t|
          [phone_idx_arr[t], state_idx_arr[t]]
        }

        [alignment, log_lik]
      end

      # ====================================================================
      # Sanitize data for JSON serialization
      # Replaces Infinity/-Infinity/NaN with finite values
      # ====================================================================
      def sanitize_for_json(obj)
        case obj
        when Float
          if obj.infinite? == 1
            1.0e+308
          elsif obj.infinite? == -1
            -1.0e+308
          elsif obj.nan?
            0.0
          else
            obj
          end
        when Array
          obj.map { |v| sanitize_for_json(v) }
        when Hash
          obj.transform_values { |v| sanitize_for_json(v) }
        else
          obj
        end
      end
    end
  end
end
