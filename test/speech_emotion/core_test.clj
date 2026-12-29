(ns speech-emotion.core-test
  (:require [clojure.string :as str]
            [midje.sweet :refer :all]
            [speech-emotion.analysis :refer [accuracy]]
            [speech-emotion.core :refer :all]
            [speech-emotion.network :as network])
  (:import (java.io ByteArrayInputStream)
           (java.nio ShortBuffer)
           (javax.sound.sampled AudioFileFormat$Type AudioFormat
                                AudioInputStream AudioSystem)))

(def wav-path "test-data/03-01-05-01-01-01-01.wav")

(facts "about wav-files"
       (count (wav-files "test-data")) => 1
       (count (wav-files "src"))       => 0)

(facts "about load-dataset"
       (let [recording (first (load-dataset "test-data"))]
         (:emotion recording) => :angry
         (:actor recording)   => 1))

(defn write-wav!
  "Silent mono WAV file, returns its path."
  [rate bits samples]
  (let [file (java.io.File/createTempFile "sound" ".wav")
        fmt (AudioFormat. rate bits 1 true false)
        bytes (ByteArrayInputStream. (byte-array (* samples (quot bits 8))))]
    (AudioSystem/write (AudioInputStream. bytes fmt samples) AudioFileFormat$Type/WAVE file)
    (.getPath file)))

(facts "about load-samples"
       (pos? (count (load-samples wav-path))) => true
       (vec (load-samples (write-wav! 48000 16 4)))        => [0.0 0.0 0.0 0.0]
       (count (load-samples (write-wav! 16000 16 16000))) => (roughly 48000 500)
       (count (load-samples (write-wav! 48000 24 48000))) => (roughly 48000 500))

(facts "about copy-block"
       (let [buffer (ShortBuffer/wrap (short-array [1 2 3]))
             block (copy-block buffer)]
         (.put buffer 0 (short 9))
         (vec block) => [1 2 3]))

(facts "about join-blocks"
       (vec (join-blocks [(short-array [16384 -32768]) (short-array [0])])) => [0.5 -1.0 0.0]
       (vec (join-blocks []))                                               => [])

(facts "about media-samples"
       (= (vec (media-samples wav-path)) (vec (load-samples wav-path))) => true
       (/ (count (load-samples wav-path)) (double (count (media-samples wav-path 16000))))
       => (roughly 3 0.05))

(facts "about extract-features"
       (let [recording (extract-features {:emotion :angry :actor 1 :path wav-path})]
         (:emotion recording)           => :angry
         (:actor recording)             => 1
         (count (:mfcc-mean recording))  => 13
         (:path recording)               => wav-path
         (count (:mfcc-parts recording)) => 39
         (pos? (:pitch-mean recording))  => true))

(facts "about extract-features with ready samples"
       (let [ready (extract-features {:samples (load-samples wav-path)})]
         (:samples ready)    => nil
         (:mfcc-mean ready)  => (:mfcc-mean (extract-features {:path wav-path}))))

(facts "about extract-all"
       (let [progress (atom 0)
             recordings [{:emotion :angry :path wav-path}
                         {:emotion :sad :path wav-path}]]
         (map :emotion (extract-all recordings progress)) => [:angry :sad]
         @progress => 2))

(facts "about progress-counter"
       (let [progress (progress-counter)]
         (swap! progress inc)
         @progress => 1
         (with-out-str (reset! progress 99)) => ""
         (str/includes? (with-out-str (reset! progress 100)) "Processed: 100")
         => true))

(facts "about best-epoch"
       (best-epoch [3.0 1.0 2.0]) => 2)

(facts "about with-vectors"
       (with-redefs [model :mlp]
         (let [recording (fn [actor x]
                           {:actor actor :loudness x :zcr x :loudness-std x :zcr-std x :peak x
                            :mfcc-mean [x] :mfcc-std [x]
                            :pitch-mean x :pitch-std x :mfcc-parts [x]})
               recordings [(recording 1 0.0) (recording 2 10.0)
                           (recording 1 2.0) (recording 2 12.0)]
               firsts (fn [] (map (comp first :vector) (with-vectors recordings)))]
           (with-redefs [speaker-normalization true] (firsts))  => [-1.0 -1.0 1.0 1.0]
           (with-redefs [speaker-normalization false] (firsts)) => [0.0 10.0 2.0 12.0])))

(facts "about input-rows"
       (with-redefs [model :cnn]
         (input-rows {:log-mel [[1.0] [2.0]]}) => [[1.0] [2.0]])
       (with-redefs [model :mlp
                     speech-emotion.analysis/feature-keys [:zcr :mfcc-mean]]
         (input-rows {:zcr 1.0 :mfcc-mean [2.0]}) => [[1.0 2.0]]))

(facts "about with-vectors for the CNN"
       (let [recordings [{:actor 1 :log-mel [[0.0 5.0] [2.0 5.0]]}
                         {:actor 1 :log-mel [[4.0 5.0] [6.0 9.0]]}
                         {:actor 2 :log-mel [[7.0 1.0] [9.0 3.0]]}]]
         (with-redefs [model :cnn speaker-normalization true]
           (let [vectors (mapv (comp vec :vector) (with-vectors recordings))]
             (peek vectors)                             => [-1.0 -1.0 1.0 1.0]
             (reduce + (take-nth 2 (flatten (pop vectors)))) => (roughly 0.0 1e-9))
           (keys (first (with-vectors recordings)))     => [:actor :vector :voice])
         (with-redefs [model :cnn speaker-normalization false]
           (vec (:vector (first (with-vectors recordings)))) => [0.0 5.0 2.0 5.0])))

(facts "about new-network"
       (with-redefs [model :mlp] (:batch-size (new-network 42 3)) => nil)
       (with-redefs [model :cnn] (:batch-size (new-network 42 7800)) => 32)
       (with-redefs [model :mlp smoothing 0.1 weight-decay 0.5]
         (select-keys (new-network 42 3) [:smoothing :weight-decay])
         => {:smoothing 0.1 :weight-decay 0.5}))

(facts "about prepare"
       (with-redefs [model :mlp]
         (let [groups (prepare {:train [{:emotion :sad :vector [0.0]}
                                        {:emotion :angry :vector [2.0]}]
                                :test  [{:emotion :calm :vector [5.0]}]})]
           (.item_float (.sum (:x (:train groups)))) => 0.0
           (.item_float (.sum (:x (:test groups))))  => 4.0
           (map #(.item_long (.narrow (:y (:train groups)) 0 % 1)) [0 1]) => [3 4]
           (:recordings (:test groups))              => [{:emotion :calm :vector [5.0]}])))

(facts "about prepare for the CNN"
       (with-redefs [model :cnn]
         (let [groups (prepare {:train [{:emotion :sad :vector (double-array [1.0 2.0])}]})]
           (.item_float (.sum (:x (:train groups)))) => 3.0)))

(facts "about network-results"
       (with-redefs [model :mlp max-epochs 500 learning-rate 0.01]
         (let [train [{:emotion :sad :vector [0.0 0.0]}
                      {:emotion :angry :vector [1.0 1.0]}]
               results (network-results 42 (prepare {:train train :validation train :test train}))]
           (:seed results)                        => 42
           (pos? (:best-epoch results))           => true
           (map :predicted (:validation results)) => [:sad :angry]
           (map :predicted (:test results))       => [:sad :angry])))

(facts "about network-results keeping the best epoch"
       (let [seed (atom nil)
             losses (atom [3.0 1.0 2.0])
             rows [{:emotion :sad :vector [0.0] :path "a"}
                   {:emotion :angry :vector [1.0] :path "b"}]]
         (with-redefs [model :mlp
                       network/set-seed! (partial reset! seed)
                       network/train! (fn [_ _ _ _ _ report] (mapv report (range 3)))
                       network/loss (fn [& _] (ffirst (swap-vals! losses rest)))
                       network/probabilities
                       (fn [& _] (repeat 2 (assoc [0.0 0.0 0.0] (count @losses) 1.0)))]
           (let [results (network-results 42 (prepare {:train rows :validation rows :test rows}))]
             @seed                            => 42
             (:best-epoch results)            => 2
             (map :predicted (:test results)) => [:calm :calm]
             (map :probabilities (:test results)) => [[0.0 1.0 0.0] [0.0 1.0 0.0]]
             (map :path (:test results)) => ["a" "b"]))))

(facts "about folds"
       (count folds)  => 11
       (first folds)  => [1 2]
       (last folds)   => [21 22])

(facts "about cross-validate"
       (with-redefs [model :mlp max-epochs 500 learning-rate 0.01 seeds [42 7 2026]]
         (let [recordings (mapcat #(vector {:actor % :emotion :sad :vector [0.0]}
                                           {:actor % :emotion :angry :vector [1.0]})
                                  [1 2 3])
               results (cross-validate [[1] [2] [3]] :actor recordings)]
           (map accuracy results) => (repeat 9 1.0)
           (map #(set (map :actor %)) results) => [#{1} #{1} #{1} #{2} #{2} #{2} #{3} #{3} #{3}]))
       (with-redefs [prepare identity
                     network-results (fn [_ groups] {:test (map :path (:test groups))})
                     seeds [42]]
         (cross-validate [[1] [2]] :actor [{:actor 1 :path "a"} {:actor 2 :path "b"}]
                         [{:actor 2 :path "extra"}])
         => [["a"] ["b" "extra"]]))

(facts "about validate"
       (with-redefs [cross-validate (fn [folds fold-key recordings] [(count folds) fold-key])
                     mixed-folds (fn [_ recordings] recordings)]
         (validate [])                                 => [11 :actor]
         (with-redefs [mixed-actors true] (validate [])) => [11 :fold]))

(facts "about mixed-folds"
       (let [mixed (mixed-folds 3 (map #(hash-map :actor %) (range 9)))]
         (sort (map :actor mixed))      => (range 9)
         (= (range 9) (map :actor mixed)) => false
         (frequencies (map :fold mixed)) => {0 3 1 3 2 3}))

(facts "about report"
       (let [runs [{:best-epoch 3
                    :validation [{:actual :sad :predicted :sad}]
                    :test [{:actual :sad :predicted :sad}
                           {:actual :angry :predicted :sad}]}]
             result (with-redefs [seeds [42]]
                      (report [{:actual :sad :predicted :angry}] runs
                              [[{:actual :sad :predicted :sad :actor 1}]
                               [{:actual :angry :predicted :sad :actor 2}]]))]
         (:centroid-accuracy result)   => 0.0
         (:best-epochs result)         => [3]
         (:validation-accuracy result) => [1.0]
         (:test-accuracy result)       => [0.5]
         (:cv-accuracy result)         => 0.5
         (:cv-std result)              => 0.5
         (:cv-folds result)            => [1.0 0.0]
         (:cv-per-actor result)        => {1 1.0 2 0.0}
         (:cv-per-emotion result)      => {:sad 1.0 :angry 0.0}
         (:confusion-matrix result)    => {[:sad :sad] 1 [:angry :sad] 1}))

(facts "about run"
       (str/includes? (with-out-str (run "no-such-folder")) "No recordings found")
       => true
       (with-redefs [load-dataset (constantly [{:speech? false}])]
         (str/includes? (with-out-str (run "only-songs")) "No recordings found")) => true)

(facts "about timed"
       (let [[result ms] (timed (fn [] (Thread/sleep 20) :done))]
         result    => :done
         (>= ms 20) => true))

(facts "about save-results!"
       (let [file (java.io.File/createTempFile "results" ".edn")]
         (save-results! (.getPath file) {:run 1})
         (save-results! (.getPath file) {:run 2})
         (map read-string (str/split-lines (slurp file)))
         => [{:run 1} {:run 2}]))