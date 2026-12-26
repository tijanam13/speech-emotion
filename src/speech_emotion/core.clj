(ns speech-emotion.core
  "Speech emotion recognition."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [speech-emotion.analysis :as analysis]
            [speech-emotion.network :as network]
            [uncomplicate.clojure-sound.core :refer [channels]]
            [uncomplicate.clojure-sound.sampled
             :refer [audio-input-stream audio-format sample-rate
                     sample-size-bits big-endian?]])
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

(defn load-samples
  "Samples of a 16-bit WAV file."
  [path]
  (with-open [stream (audio-input-stream (io/file path))]
    (let [fmt (audio-format stream)]
      (when-not (and (= 16 (sample-size-bits fmt)) (== 48000 (sample-rate fmt)))
        (throw (ex-info "Only 16-bit 48 kHz WAV files are supported" {:path path})))
      (analysis/samples-from-bytes (.readAllBytes stream)
                                   (channels fmt)
                                   (big-endian? fmt)))))

(defn extract-features
  "Emotion and features of one recording."
  [recording]
  (merge recording (analysis/features (load-samples (:path recording)))))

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

(def hidden
  "Neurons in the hidden layer."
  16)

(def max-epochs
  "Upper limit for early stopping."
  500)

(def learning-rate
  "Adam learning rate."
  0.01)

(def seeds
  "Seeds tried for each setting."
  [42 7 2026])

(def speaker-normalization
  "Scale features within each actor?"
  true)

(defn with-vectors
  "Recordings with their feature vectors."
  [recordings]
  (let [rs (mapv #(assoc % :vector (analysis/feature-vector %)) recordings)]
    (if speaker-normalization
      (let [stats (update-vals (group-by :actor rs)
                               #(analysis/feature-stats (map :vector %)))]
        (mapv #(update % :vector (partial analysis/normalize (stats (:actor %)))) rs))
      rs)))

(defn best-epoch
  "Epoch with the lowest loss."
  [losses]
  (inc (apply min-key losses (range (count losses)))))

(defn prepare
  "Tensors of each group, scaled like train."
  [groups]
  (let [stats (analysis/feature-stats (map :vector (:train groups)))]
    (update-vals groups
                 (fn [rs]
                   {:recordings rs
                    :x (network/float-tensor (map #(analysis/normalize stats (:vector %)) rs))
                    :y (network/long-tensor (map #(analysis/emotion-index (:emotion %)) rs))}))))

(defn network-results
  "Trains with early stopping, then predicts."
  [seed {:keys [train validation test]}]
  (let [new-net (fn []
                  (network/set-seed! seed)
                  (network/make-network (.size (:x train) 1) hidden (count analysis/emotion-order)))
        probe (new-net)
        epochs (best-epoch (network/train! probe (:x train) (:y train) max-epochs learning-rate
                                           (fn [_] (network/loss probe (:x validation) (:y validation)))))
        net (new-net)
        results (fn [{:keys [recordings x]}]
                  (map (fn [r i] {:actual    (:emotion r)
                                  :predicted (analysis/index->emotion i)
                                  :actor     (:actor r)})
                       recordings (network/predict net x)))]
    (network/train! net (:x train) (:y train) epochs learning-rate)
    {:seed       seed
     :best-epoch epochs
     :validation (results validation)
     :test       (results test)}))

(def folds
  "Man and woman pairs for cross-validation."
  (partition 2 (range 1 23)))

(def mixed-actors
  "Mix actors in cross-validation?"
  false)

(defn mixed-folds
  "Recordings in random folds, actors mixed."
  [fold-count recordings]
  (let [shuffled (java.util.ArrayList. ^java.util.Collection recordings)]
    (java.util.Collections/shuffle shuffled (java.util.Random. 42))
    (map-indexed #(assoc %2 :fold (mod %1 fold-count)) shuffled)))

(defn cross-validate
  "Test results of each fold."
  [folds fold-key recordings]
  (for [[test-fold stop-fold] (partition 2 1 (map set (concat folds (take 1 folds))))
        :let [groups (prepare (group-by #(condp contains? (fold-key %)
                                           test-fold :test
                                           stop-fold :validation
                                           :train)
                                        recordings))]
        seed seeds]
    (:test (network-results seed groups))))

(defn timed
  "Result and duration in ms."
  [f]
  (let [start (System/nanoTime)
        result (f)]
    [result (quot (- (System/nanoTime) start) 1000000)]))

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
            [cv-results cv-ms] (timed #(vec (if mixed-actors
                                              (cross-validate (map vector (range (count folds))) :fold
                                                              (mixed-folds (count folds) development))
                                              (cross-validate folds :actor development))))
            result (assoc (report (analysis/evaluate train test) runs cv-results)
                     :date (str (java.time.LocalDate/now))
                     :features analysis/feature-keys
                     :frame-size analysis/frame-size
                     :speaker-normalization speaker-normalization
                     :mixed-actors mixed-actors
                     :hidden hidden
                     :learning-rate learning-rate
                     :seeds seeds
                     :extract-ms extract-ms
                     :train-ms train-ms
                     :cv-ms cv-ms)]
        (println "Train:" (count train) "Validation:" (count validation) "Test:" (count test))
        (doseq [[k v] (sort-by key result)]
          (println (name k) v))
        (save-results! "results.edn" result)
        (println "Results saved to results.edn")))))

(defn -main
  [& args]
  (run (or (first args) "ravdess"))
  (shutdown-agents))