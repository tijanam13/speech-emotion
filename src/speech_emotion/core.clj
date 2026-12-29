(ns speech-emotion.core
  "Speech emotion recognition."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [speech-emotion.analysis :as analysis]
            [speech-emotion.compat]
            [speech-emotion.network :as network]
            [uncomplicate.clojure-sound.core :refer [channels]]
            [uncomplicate.clojure-sound.sampled
             :refer [audio-input-stream audio-format sample-rate
                     sample-size-bits big-endian?]])
  (:import (java.nio ShortBuffer)
           (org.bytedeco.javacv FFmpegFrameGrabber))
  (:gen-class))

(defn wav-files
  "All .wav files in a folder and its subfolders."
  [folder]
  (filter (fn [f]
            (and (.isFile f)
                 (str/ends-with? (.getName f) ".wav")))
          (file-seq (io/file folder))))

(defn load-dataset
  "One map per recording: labels and file path."
  [folder]
  (map (fn [f]
         (assoc (analysis/parse-file-name (.getName f))
           :path (.getPath f)))
       (wav-files folder)))

(defn copy-block
  "Copy of FFmpeg's reused sound buffer."
  ^shorts [^ShortBuffer buffer]
  (let [block (short-array (.remaining buffer))]
    (.get buffer block)
    block))

(defn join-blocks
  "Sound blocks as samples between ±1."
  [blocks]
  (let [xs (double-array (reduce + (map count blocks)))]
    (reduce (fn [^long offset ^shorts block]
              (dotimes [i (alength block)]
                (aset xs (+ offset i) (/ (aget block i) 32768.0)))
              (+ offset (alength block)))
            0
            blocks)
    xs))

(defn media-samples
  "Mono sound of any file, 48 kHz by default."
  ([path]
   (media-samples path 48000))
  ([^String path rate]
   (with-open [grabber (doto (FFmpegFrameGrabber. path)
                         (.setSampleRate rate)
                         (.setAudioChannels 1)
                         (.start))]
     (loop [blocks []]
       (if-let [frame (.grabSamples grabber)]
         (recur (conj blocks (copy-block (aget (.samples frame) 0))))
         (join-blocks blocks))))))

(defn load-samples
  "Samples of a 16-bit WAV file."
  [path]
  (with-open [stream (audio-input-stream (io/file path))]
    (let [fmt (audio-format stream)]
      (if (and (= 16 (sample-size-bits fmt)) (== 48000 (sample-rate fmt)))
        (analysis/samples-from-bytes (.readAllBytes stream)
                                     (channels fmt)
                                     (big-endian? fmt))
        (media-samples path)))))

(defn extract-features
  "Emotion and features of one recording."
  [recording]
  (merge (dissoc recording :samples)
         (analysis/features (or (:samples recording) (load-samples (:path recording))))))

(defn extract-all
  "Features of all recordings, in parallel."
  [recordings progress]
  (doall (pmap (fn [recording]
                 (let [result (extract-features recording)]
                   (swap! progress inc)
                   result))
               recordings)))

(defn progress-counter
  "Atom that prints every 100 files."
  []
  (let [progress (atom 0)]
    (add-watch progress :print
               (fn [_ _ _ n]
                 (when (zero? (mod n 100))
                   (println "Processed:" n "files"))))
    progress))

(def model
  "Network type: :mlp or :cnn."
  :mlp)

(def hidden
  "Neurons in the hidden layer."
  64)

(def max-epochs
  "Upper limit for early stopping."
  (if (= model :cnn) 40 100))

(def learning-rate
  "Adam learning rate."
  (if (= model :cnn) 0.001 0.01))

(def seeds
  "Seeds tried for each setting."
  [42 7 2026])

(def speaker-normalization
  "Scale features within each actor?"
  true)

(def smoothing
  "Label share given to all emotions."
  0.1)

(def weight-decay
  "How strongly weights shrink in training."
  (if (= model :cnn) 0.5 1.0))

(defn input-rows
  "Log-mel frames, or one feature vector."
  [recording]
  (if (= model :cnn)
    (:log-mel recording)
    [(analysis/feature-vector recording)]))

(defn with-rows
  "Recordings with their unscaled inputs."
  [recordings]
  (map #(assoc % :rows (input-rows %)) recordings))

(defn voices
  "Mean and std of each actor's rows."
  [recordings]
  (update-vals (group-by :actor recordings) #(analysis/feature-stats (mapcat :rows %))))

(defn scaled
  "Recording with its input scaled by stats."
  [recording stats]
  (let [numbers (if (= model :cnn) float-array double-array)
        scale (if stats (partial analysis/normalize stats) identity)]
    (-> recording
        (assoc :vector (numbers (mapcat scale (:rows recording))))
        (dissoc :rows :log-mel))))

(defn with-vectors
  "Recordings with their network inputs."
  [recordings]
  (let [rs (with-rows recordings)
        stats (if speaker-normalization (voices rs) {})]
    (mapv (fn [r]
            (let [voice (stats (:actor r))]
              (assoc (scaled r voice) :voice voice)))
          rs)))

(defn best-epoch
  "Epoch with the lowest loss."
  [losses]
  (inc (apply min-key losses (range (count losses)))))

(defn prepare
  "Tensors of each group, scaled like train."
  [groups]
  (let [scale (if (= model :cnn)
                identity
                (partial analysis/normalize
                         (analysis/feature-stats (map :vector (:train groups)))))]
    (update-vals groups
                 (fn [rs]
                   {:recordings rs
                    :x (network/float-tensor (map (comp scale :vector) rs))
                    :y (network/long-tensor (map #(analysis/emotion-index (:emotion %)) rs))}))))

(defn new-network
  "Fresh network of the chosen model."
  [seed inputs]
  (network/set-seed! seed)
  (let [outputs (count analysis/emotion-order)]
    (assoc (if (= model :cnn)
             (network/make-cnn analysis/image-frames analysis/image-mels outputs)
             (network/make-network inputs hidden outputs))
      :smoothing smoothing
      :weight-decay weight-decay)))

(defn timed
  "Result and duration in ms."
  [f]
  (let [start (System/nanoTime)
        result (f)]
    [result (quot (- (System/nanoTime) start) 1000000)]))

(defn network-results
  "Trains once, keeps best epoch's predictions."
  [seed {:keys [train validation test]}]
  (let [net (new-network seed (.size (:x train) 1))
        evaluate (fn [_]
                   {:loss       (network/loss net (:x validation) (:y validation))
                    :validation (network/probabilities net (:x validation))
                    :test       (network/probabilities net (:x test))})
        [epochs ms] (timed #(network/train! net (:x train) (:y train)
                                            max-epochs learning-rate evaluate))
        best (best-epoch (mapv :loss epochs))
        kept (epochs (dec best))
        results (fn [group predictions]
                  (map (fn [r p] {:actual        (:emotion r)
                                  :predicted     (analysis/best-emotion p)
                                  :probabilities p
                                  :actor         (:actor r)
                                  :path          (:path r)})
                       (:recordings group) predictions))]
    (println "Seed" seed "best epoch" best "of" max-epochs "in" ms "ms")
    {:seed       seed
     :best-epoch best
     :validation (results validation (:validation kept))
     :test       (results test (:test kept))}))

(def folds
  "Man and woman pairs for cross-validation."
  (partition 2 (range 1 23)))

(def mixed-actors
  "Mix actors in cross-validation?"
  false)

(defn shuffled
  "Items in random order, always the same."
  [items]
  (let [xs (java.util.ArrayList. ^java.util.Collection items)]
    (java.util.Collections/shuffle xs (java.util.Random. 42))
    (vec xs)))

(defn mixed-folds
  "Recordings in random folds, actors mixed."
  [fold-count recordings]
  (map-indexed #(assoc %2 :fold (mod %1 fold-count)) (shuffled recordings)))

(defn cross-validate
  "Test results of each fold."
  [folds fold-key recordings & [only-tested]]
  (for [[test-fold stop-fold] (partition 2 1 (map set (concat folds (take 1 folds))))
        :let [_ (System/gc)
              extra (filter (comp test-fold fold-key) only-tested)
              groups (-> (group-by #(condp contains? (fold-key %)
                                      test-fold :test
                                      stop-fold :validation
                                      :train)
                                   recordings)
                         (update :test into extra)
                         prepare)]
        seed seeds]
    (:test (network-results seed groups))))

(defn validate
  "Cross-validation with separate or mixed actors."
  [recordings]
  (if mixed-actors
    (let [n (count folds)]
      (cross-validate (map vector (range n)) :fold (mixed-folds n recordings)))
    (cross-validate folds :actor recordings)))

(defn save-results!
  "Appends one run to a results file."
  [file run]
  (spit file (prn-str run) :append true))

(defn report
  "Main numbers of one run."
  [predictions runs cv-results]
  (let [accuracies (fn [k] (mapv #(analysis/accuracy (k %)) runs))
        cv (mapv analysis/accuracy cv-results)
        cv-all (apply concat cv-results)
        nn-predictions (:test (first runs))]
    (assoc (analysis/summary predictions nn-predictions)
      :confusion-matrix (analysis/confusion-matrix nn-predictions)
      :best-epochs (mapv :best-epoch runs)
      :validation-accuracy (accuracies :validation)
      :test-accuracy (accuracies :test)
      :cv-accuracy (analysis/average cv)
      :cv-std (analysis/std-dev cv)
      :cv-folds (mapv analysis/average (partition (count seeds) cv))
      :cv-per-actor (into (sorted-map) (update-vals (group-by :actor cv-all) analysis/accuracy))
      :cv-per-emotion (analysis/emotion-accuracy cv-all))))

(defn run
  "Trains, tests and prints results."
  [folder]
  (let [recordings (filter :speech? (load-dataset folder))]
    (println "Folder:" folder)
    (println "Speech recordings found:" (count recordings))
    (if (empty? recordings)
      (println "No recordings found. Check the path to the RAVDESS folder.")
      (let [[dataset extract-ms] (timed #(with-vectors (extract-all recordings (progress-counter))))
            {:keys [train validation test] :as split} (analysis/split-by-actor dataset)
            [runs train-ms] (timed #(let [groups (prepare split)]
                                      (mapv (fn [seed] (network-results seed groups)) seeds)))
            development (concat train validation)
            [cv-results cv-ms] (timed #(vec (validate development)))
            result (assoc (report (analysis/evaluate train test) runs cv-results)
                     :date (str (java.time.LocalDate/now))
                     :features analysis/feature-keys
                     :frame-size analysis/frame-size
                     :speaker-normalization speaker-normalization
                     :mixed-actors mixed-actors
                     :model model
                     :hidden (if (= model :cnn) network/channels hidden)
                     :max-epochs max-epochs
                     :smoothing smoothing
                     :weight-decay weight-decay
                     :learning-rate learning-rate
                     :seeds seeds
                     :extract-ms extract-ms
                     :train-ms train-ms
                     :cv-ms cv-ms)]
        (println "Train:" (count train) "Validation:" (count validation) "Test:" (count test))
        (doseq [[k v] (sort-by key result)]
          (println (name k) v))
        (save-results! "results.edn" result)
        (println "Results saved to results.edn")
        result))))

(defn -main
  [& args]
  (run (or (first args) "ravdess"))
  (shutdown-agents))