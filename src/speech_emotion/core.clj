(ns speech-emotion.core
  "Speech emotion recognition."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [speech-emotion.analysis :as analysis]
            [speech-emotion.network :as network]
            [uncomplicate.clojure-sound.core :refer [channels]]
            [uncomplicate.clojure-sound.sampled
             :refer [audio-input-stream audio-format sample-rate
                     sample-size-bits big-endian? frame-length]])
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

(defn audio-info
  "Sample rate, channels, bits and duration of a WAV file."
  [path]
  (with-open [stream (audio-input-stream (io/file path))]
    (let [fmt (audio-format stream)
          rate (sample-rate fmt)]
      {:sample-rate      rate
       :channels         (channels fmt)
       :bits-per-sample  (sample-size-bits fmt)
       :duration-seconds (/ (frame-length stream) rate)})))

(defn load-samples
  "Samples of a 16-bit WAV file."
  [path]
  (with-open [stream (audio-input-stream (io/file path))]
    (let [fmt (audio-format stream)]
      (when (not= 16 (sample-size-bits fmt))
        (throw (ex-info "Only 16-bit WAV files are supported" {:path path})))
      (analysis/samples-from-bytes (.readAllBytes stream)
                                   (channels fmt)
                                   (big-endian? fmt)))))

(defn extract-features
  "Emotion and features of one recording."
  [recording]
  (assoc (analysis/features (load-samples (:path recording)))
    :emotion (:emotion recording)))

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

(defn network-results
  "Trains the network, predicts test."
  [train test]
  (network/set-seed! 42)
  (let [stats (analysis/feature-stats (map analysis/feature-vector train))
        inputs (fn [recordings]
                 (map #(analysis/normalize stats (analysis/feature-vector %))
                      recordings))
        net (network/make-network (count (analysis/feature-vector (first train)))
                                  16
                                  (count analysis/emotion-order))]
    (network/train! net
                    (inputs train)
                    (map #(analysis/emotion-index (:emotion %)) train)
                    500
                    0.01)
    (analysis/label-results (map :emotion test)
                            (map analysis/index->emotion
                                 (network/predict net (inputs test))))))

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

(defn run
  "Trains, tests and prints results."
  [folder]
  (let [recordings (filter :speech? (load-dataset folder))]
    (println "Folder:" folder)
    (println "Speech recordings found:" (count recordings))
    (if (empty? recordings)
      (println "No recordings found. Check the path to the RAVDESS folder.")
      (let [split (analysis/split-by-actor recordings)
            progress (progress-counter)
            [[train test] extract-ms]
            (timed #(let [train (future (extract-all (:train split) progress))
                          test (future (extract-all (:test split) progress))]
                      [@train @test]))
            predictions (analysis/evaluate train test)
            [nn-predictions train-ms] (timed #(network-results train test))]
        (println "Train:" (count train) "Test:" (count test))
        (println "Feature extraction time:" extract-ms "ms")
        (println "Network training time:" train-ms "ms")
        (println "Nearest centroid accuracy:" (analysis/accuracy predictions))
        (println "Neural network accuracy:" (analysis/accuracy nn-predictions))
        (println "Neural network accuracy per emotion:"
                 (analysis/emotion-accuracy nn-predictions))
        (println "Neural network confusion matrix:"
                 (analysis/confusion-matrix nn-predictions))
        (save-results! "results.edn"
                       (assoc (analysis/summary predictions nn-predictions)
                         :date (str (java.time.LocalDate/now))
                         :features analysis/feature-keys
                         :frame-size analysis/frame-size
                         :pre-emphasis analysis/pre-emphasis-factor
                         :extract-ms extract-ms
                         :train-ms train-ms))
        (println "Results saved to results.edn")))))

(defn -main
  [& args]
  (run (or (first args) "ravdess"))
  (shutdown-agents))