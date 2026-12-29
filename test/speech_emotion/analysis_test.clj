(ns speech-emotion.analysis-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.analysis :refer :all]))

;; labels

(facts "about file-name-parts"
       (file-name-parts "03-01-05-02-01-02-12.wav")
       => ["03" "01" "05" "02" "01" "02" "12"])

(facts "about gender"
       (gender 1)  => :male
       (gender 12) => :female)

(facts "about parse-file-name"
       (let [recording (parse-file-name "03-01-05-02-01-02-12.wav")]
         (:emotion recording)    => :angry
         (:intensity recording)  => :strong
         (:statement recording)  => "Kids are talking by the door"
         (:repetition recording) => 2
         (:actor recording)      => 12
         (:gender recording)     => :female
         (:speech? recording)    => true)
       (:gender (parse-file-name "03-01-01-01-01-01-01.wav")) => :male
       (:speech? (parse-file-name "03-02-01-01-01-01-01.wav")) => false)

(facts "about parse-crema-name"
       (parse-crema-name "1001_DFA_ANG_XX.wav") => {:emotion :angry :actor 1001 :sentence "DFA"
                                                    :level "XX" :usable? true}
       (map #(:emotion (parse-crema-name (str "1091_IEO_" % "_LO.wav")))
            ["DIS" "FEA" "HAP" "NEU" "SAD"])    => [:disgust :fearful :happy :neutral :sad]
       (:usable? (parse-crema-name "1006_TIE_HAP_XX.wav")) => false)

(facts "about actor-group"
       (actor-group {:actor 23}) => :test
       (actor-group {:actor 21}) => :validation
       (actor-group {:actor 1})  => :train)

(facts "about split-by-actor"
       (let [split (split-by-actor [{:actor 1} {:actor 23} {:actor 21} {:actor 5} {:actor 24}])]
         (map :actor (:train split))      => [1 5]
         (map :actor (:validation split)) => [21]
         (map :actor (:test split))       => [23 24]))

;; features

(facts "about samples-from-bytes"
       (vec (samples-from-bytes (byte-array [0 64 0 -64]) 1 false)) => [0.5 -0.5]
       (vec (samples-from-bytes (byte-array [64 0]) 1 true))        => [0.5]
       (vec (samples-from-bytes (byte-array []) 1 false))           => []
       (vec (samples-from-bytes (byte-array [0 64 0 -64]) 2 false)) => [0.5])

(facts "about rms"
       (rms (double-array [0.5 -0.5 0.5 -0.5]) 0 4) => 0.5
       (rms (double-array [3.0 4.0 0.5 -0.5]) 2 4) => 0.5
       (rms (double-array [1.0]) 0 0)             => 0.0)

(facts "about crossing-rate"
       (crossing-rate (double-array [1.0 -1.0 1.0 -1.0]) 0 4) => 1.0
       (crossing-rate (double-array [1.0 -1.0 2.0 3.0]) 0 4)  => (roughly 0.6667 0.001)
       (crossing-rate (double-array [1.0 2.0 3.0]) 0 3)       => 0.0
       (crossing-rate (double-array [1.0]) 0 1)               => 0.0)

(facts "about frame-starts"
       (frame-starts 2 2 5) => [0 2]
       (frame-starts 2 1 3) => [0 1]
       (frame-starts 4 2 2) => [])

(facts "about frame-values"
       (frame-values rms (double-array [0.5 -0.5]))        => [0.5]
       (count (frame-values rms (double-array 2400 0.5))) => 3)

(facts "about peak"
       (peak [0.1 0.7 0.3]) => 0.7
       (peak [])            => 0.0)

;; mfcc

(facts "about hz->mel and mel->hz"
       (hz->mel 0.0)              => 0.0
       (hz->mel 700.0)            => (roughly 781.1728 0.001)
       (mel->hz (hz->mel 1000.0)) => (roughly 1000.0 1e-9))

(facts "about hamming"
       (vec (hamming 3)) => (just [(roughly 0.08) (roughly 1.0) (roughly 0.08)]))

(facts "about mel-filterbank"
       (let [[a b] (mel-filterbank 2 16 16000 8000)]
         (:start a)        => 0
         (vec (:weights a)) => (just [(roughly 1.0) (roughly 0.6667 0.001)
                                      (roughly 0.3333 0.001)])
         (count (:weights b)) => 8)
       (count (mel-filterbank 26 2048 48000 24000)) => 26
       (every? #(pos? (count (:weights %))) (mel-filterbank 26 2048 48000 8000)) => true
       (let [{:keys [start weights]} (peek (mel-filterbank 26 2048 48000 8000))]
         (* (+ start (count weights)) (/ 48000 2048.0)) => (roughly 8000 24)))

(facts "about log-mel!"
       (vec (log-mel! (double-array 2)
                      [{:start 0 :weights (double-array [1.0 0.5])}
                       {:start 2 :weights (double-array [1.0])}]
                      (double-array [2.0 0.0 4.0 0.0 5.0 0.0])))
       => (just [(roughly (Math/log 4.0)) (roughly (Math/log 5.0))]))

(facts "about power-spectrum!"
       (vec (power-spectrum! (double-array [3.0 4.0 1.0 2.0])))
       => [25.0 0.0 5.0 0.0])

(facts "about frame-pitch"
       (frame-pitch (doto (double-array 1000) (aset 0 10.0) (aset 200 8.0))) => 240.0
       (frame-pitch (doto (double-array 1000) (aset 0 10.0) (aset 200 1.0))) => 0.0
       (frame-pitch (doto (double-array 1000) (aset 0 10.0) (aset 800 8.0))) => 60.0
       (frame-pitch (double-array 1000))                                    => 0.0)

(facts "about spectral-frames"
       (let [tone (double-array (map #(Math/sin (/ (* 2 Math/PI 200 %) 48000.0)) (range 2400)))
             silence (spectral-frames (double-array 2400))
             coefficients (first (first silence))]
         (count silence)                         => 3
         (count coefficients)                    => 13
         (first coefficients)                    => (roughly -1197.344 0.001)
         (second coefficients)                   => (roughly 0.0 1e-6)
         (second (first silence))                => 0.0
         (map count (map peek silence))          => [64 64 64]
         (first (peek (first silence)))          => (roughly (Math/log 1e-10))
         (identical? (peek (first silence)) (peek (second silence))) => false
         (= (seq (peek (first silence))) (seq (peek (first (spectral-frames tone))))) => false
         (second (first (spectral-frames tone))) => (roughly 200.0 3.0)
         (first (ffirst (spectral-frames tone))) => (roughly -185.473 0.001))
       (spectral-frames (double-array 4)) => [])

(facts "about columns"
       (columns 2 (map double-array [[1 2] [3 4]])) => [[1.0 3.0] [2.0 4.0]]
       (columns 2 [])                               => [[0.0] [0.0]])

(facts "about column-stats"
       (column-stats 2 (map double-array [[1 2] [3 4]])) => {:mean [2.0 3.0] :std [1.0 1.0]}
       (column-stats 2 [])                                => {:mean [0.0 0.0] :std [0.0 0.0]})

(facts "about part-means"
       (part-means 1 2 (mapv double-array [[1] [3] [5] [7]])) => [2.0 6.0]
       (part-means 2 3 (mapv double-array [[1 2] [3 4] [5 6]])) => [1.0 2.0 3.0 4.0 5.0 6.0]
       (part-means 1 2 [])                                   => [0.0 0.0])

(facts "about middle-frames"
       (let [long-frames (middle-frames (vec (range 304)))
             short-frames (middle-frames [:a :b])]
         (count long-frames)                         => 150
         [(first long-frames) (peek long-frames)]    => [2 300]
         (count short-frames)                        => 150
         [(first short-frames) (peek short-frames)]  => [:a :b]
         (map vec (distinct (map vec (middle-frames [])))) => [(repeat 64 0.0)]))

(facts "about features"
       (count (:log-mel (features (double-array 4)))) => 150
       (dissoc (features (double-array [0.5 -0.5 0.5 -0.5])) :log-mel)
       => {:loudness 0.5 :zcr 1.0 :loudness-std 0.0 :zcr-std 0.0 :peak 0.5
           :mfcc-mean (vec (repeat 13 0.0)) :mfcc-std (vec (repeat 13 0.0))
           :mfcc-parts (vec (repeat 39 0.0))
           :pitch-mean 0.0 :pitch-std 0.0})

(facts "about features of silence, then two tones"
       (let [tone (fn [hz] (map #(* 0.5 (Math/sin (/ (* 2 Math/PI hz %) 48000.0))) (range 4800)))
             result (features (double-array (concat (repeat 4800 0.0) (tone 200) (tone 300))))]
         (:peak result)                  => (roughly 0.3536 0.01)
         (:loudness result)              => (roughly 0.2887 0.001)
         (pos? (:loudness-std result))   => true
         (pos? (:zcr-std result))        => true
         (every? pos? (:mfcc-std result)) => true
         (:pitch-mean result)            => (roughly 250.0 15.0)
         (:pitch-std result)             => (roughly 50.0 10.0)))

;; classifier

(def train-data
  [{:emotion :angry :loudness 0.5 :zcr 0.5}
   {:emotion :angry :loudness 1.0 :zcr 1.0}
   {:emotion :sad   :loudness 0.0 :zcr 0.0}])

(facts "about average"
       (average [1 2 3])     => 2
       (average [0.25 0.75]) => 0.5)

(facts "about centroid"
       (centroid [{:loudness 0.25 :zcr 0.5} {:loudness 0.75 :zcr 1.0}])
       => {:loudness 0.5 :zcr 0.75})

(facts "about centroids"
       (centroids train-data) => {:angry {:loudness 0.75 :zcr 0.75}
                                  :sad   {:loudness 0.0 :zcr 0.0}})

(facts "about distance"
       (distance {:loudness 0.0 :zcr 0.0} {:loudness 3.0 :zcr 4.0}) => 5.0
       (distance {:loudness 0.5 :zcr 0.5} {:loudness 0.5 :zcr 0.5}) => 0.0)

(facts "about predict"
       (let [cs {:angry {:loudness 0.5 :zcr 0.5}
                 :sad   {:loudness 0.1 :zcr 0.1}}]
         (predict cs {:loudness 0.4 :zcr 0.4})   => :angry
         (predict cs {:loudness 0.05 :zcr 0.05}) => :sad))

(facts "about evaluate"
       (evaluate train-data [{:emotion :sad :loudness 0.1 :zcr 0.1}])
       => [{:actual :sad :predicted :sad}])

;; results

(def results
  [{:actual :angry :predicted :angry}
   {:actual :sad   :predicted :angry}])

(facts "about accuracy"
       (accuracy results) => 0.5)

(facts "about confusion-matrix"
       (confusion-matrix results) => {[:angry :angry] 1
                                      [:sad :angry]   1})

(facts "about emotion-accuracy"
       (emotion-accuracy results) => {:angry 1.0 :sad 0.0})

(facts "about summary"
       (summary results results)
       => {:centroid-accuracy   0.5
           :network-accuracy    0.5
           :network-per-emotion {:angry 1.0 :sad 0.0}})

;; network data

(facts "about emotion-index and index->emotion"
       (emotion-index :neutral)    => 0
       (emotion-index :surprised)  => 7
       (index->emotion 4)          => :angry
       (index->emotion (emotion-index :sad)) => :sad)

(facts "about feature-vector"
       (feature-vector {:emotion :sad :loudness 0.1 :zcr 0.2
                        :loudness-std 0.3 :zcr-std 0.4 :peak 0.5
                        :mfcc-mean [0.6 0.7] :mfcc-std [0.8 0.9]
                        :pitch-mean 1.2 :pitch-std 1.3 :mfcc-parts [1.4 1.5]})
       => [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.2 1.3 1.4 1.5])

(facts "about std-dev"
       (std-dev [1.0 1.0 1.0]) => 0.0
       (std-dev [0.0 2.0])     => 1.0)

(facts "about feature-stats"
       (feature-stats [[0.0 1.0] [2.0 1.0]]) => {:means [1.0 1.0] :stds [1.0 0.0]})

(facts "about normalize"
       (normalize {:means [1.0 1.0] :stds [1.0 0.0]} [2.0 5.0]) => [1.0 0.0])

(facts "about mean-row"
       (mean-row [[1.0 2.0] [3.0 6.0]]) => [2.0 4.0])

(facts "about best-emotion"
       (best-emotion [0.1 0.2 0.6 0.1]) => :happy)

(facts "about average-voice"
       (average-voice [{:means [2.0] :stds [3.0]} {:means [4.0] :stds [5.0]}])
       => {:means [3.0] :stds [4.0]})

(facts "about blend"
       (let [voice {:means [8.0] :stds [0.0]}
             average {:means [0.0] :stds [4.0]}]
         (blend 4 0 voice average)  => voice
         (blend 4 12 voice average) => {:means [2.0] :stds [3.0]}))