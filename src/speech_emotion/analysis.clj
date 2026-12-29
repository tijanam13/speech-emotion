(ns speech-emotion.analysis
  "Labels, audio features and classifiers."
  (:require [clojure.string :as str])
  (:import (java.nio ByteBuffer ByteOrder)
           (org.bytedeco.javacpp DoublePointer)
           (org.bytedeco.fftw.global fftw3)))

;; labels

(def emotions
  {"01" :neutral
   "02" :calm
   "03" :happy
   "04" :sad
   "05" :angry
   "06" :fearful
   "07" :disgust
   "08" :surprised})

(def intensities
  {"01" :normal
   "02" :strong})

(def statements
  {"01" "Kids are talking by the door"
   "02" "Dogs are sitting by the door"})

(def test-actors #{23 24})

(def validation-actors #{21 22})

(defn file-name-parts
  "Parts of a RAVDESS file name, without .wav."
  [file-name]
  (str/split (str/replace file-name #"\.wav$" "") #"-"))

(defn gender
  "Odd actors are male, even actors are female."
  [actor]
  (if (odd? actor) :male :female))

(defn parse-file-name
  "Labels from a RAVDESS file name."
  [file-name]
  (let [[_ vocal emotion intensity statement repetition actor]
        (file-name-parts file-name)
        actor (Integer/parseInt actor)]
    {:emotion    (get emotions emotion)
     :intensity  (get intensities intensity)
     :statement  (get statements statement)
     :repetition (Integer/parseInt repetition)
     :actor      actor
     :gender     (gender actor)
     :speech?    (= vocal "01")}))

(def crema-emotions
  "Emotion codes in CREMA-D names."
  {"ANG" :angry
   "DIS" :disgust
   "FEA" :fearful
   "HAP" :happy
   "NEU" :neutral
   "SAD" :sad})

(def bad-clips
  "CREMA-D clips: two emotions or silent."
  #{"1006_TIE_HAP_XX.wav" "1006_TIE_NEU_XX.wav"
    "1013_WSI_DIS_XX.wav" "1013_WSI_SAD_XX.wav"
    "1017_IWW_ANG_XX.wav" "1017_IWW_FEA_XX.wav"
    "1076_MTI_SAD_XX.wav"})

(defn parse-crema-name
  "Labels from a CREMA-D file name."
  [file-name]
  (let [[actor sentence emotion level] (str/split file-name #"[_.]")]
    {:emotion  (crema-emotions emotion)
     :actor    (Integer/parseInt actor)
     :sentence sentence
     :level    level
     :usable?  (not (contains? bad-clips file-name))}))

(defn actor-group
  "Train, validation or test, by actor."
  [recording]
  (condp contains? (:actor recording)
    test-actors :test
    validation-actors :validation
    :train))

(defn split-by-actor
  "Splits recordings into :train, :validation and :test."
  [dataset]
  (group-by actor-group dataset))

;; statistics

(defn average
  "Average of a list of numbers."
  [numbers]
  (/ (reduce + numbers) (count numbers)))

(defn mean-row
  "Average of each column."
  [rows]
  (apply mapv (comp average vector) rows))

(defn std-dev
  "Standard deviation of numbers."
  [numbers]
  (let [m (average numbers)]
    (Math/sqrt (average (map (fn [x] (* (- x m) (- x m))) numbers)))))

(defn peak
  "Largest number, 0.0 if there are none."
  [numbers]
  (if (empty? numbers) 0.0 (apply max numbers)))

;; features

(def frame-size
  "Samples in one frame: 25 ms at 48 kHz."
  1200)

(def frame-step
  "Samples between frame starts: 10 ms at 48 kHz."
  480)

(defn samples-from-bytes
  "16-bit audio bytes to samples between -1.0 and 1.0 (first channel)."
  [^bytes audio-bytes channel-count big-endian]
  (let [buffer (.order (ByteBuffer/wrap audio-bytes)
                       (if big-endian
                         ByteOrder/BIG_ENDIAN
                         ByteOrder/LITTLE_ENDIAN))
        step (* 2 (long channel-count))
        n (quot (alength audio-bytes) step)
        samples (double-array n)]
    (dotimes [i n]
      (aset samples i (/ (.getShort buffer (int (* i step))) 32768.0)))
    samples))

(defn rms
  "RMS of samples from start to end."
  ^double [^doubles xs ^long start ^long end]
  (if (< start end)
    (Math/sqrt (/ (loop [i start acc 0.0]
                    (if (< i end)
                      (recur (inc i) (+ acc (* (aget xs i) (aget xs i))))
                      acc))
                  (- end start)))
    0.0))

(defn crossing-rate
  "Zero-crossing rate from start to end."
  [^doubles xs ^long start ^long end]
  (let [pairs (- end start 1)]
    (if (pos? pairs)
      (double (/ (loop [i (inc start) changes 0]
                   (if (< i end)
                     (recur (inc i) (if (= (pos? (aget xs (dec i))) (pos? (aget xs i)))
                                      changes
                                      (inc changes)))
                     changes))
                 pairs))
      0.0)))

(defn frame-starts
  "Start of each full frame of n samples."
  [n step length]
  (range 0 (inc (- length n)) step))

(defn frame-values
  "f of each frame, or of all samples if none is full."
  [f ^doubles xs]
  (let [starts (frame-starts frame-size frame-step (alength xs))]
    (if (empty? starts)
      [(f xs 0 (alength xs))]
      (map #(f xs % (+ % frame-size)) starts))))

;; mfcc

(def fft-size
  "FFT length: first power of two above frame-size."
  2048)

(def mel-count
  "Number of mel filters."
  26)

(def mfcc-count
  "MFCC coefficients kept per frame."
  13)

(defn hz->mel
  "Hertz to mel."
  ^double [^double hz]
  (* 2595.0 (Math/log10 (+ 1.0 (/ hz 700.0)))))

(defn mel->hz
  "Mel to hertz."
  ^double [^double mel]
  (* 700.0 (- (Math/pow 10.0 (/ mel 2595.0)) 1.0)))

(defn mel-filterbank
  "Triangular filters, each a start bin and weights."
  [filters n rate top-hz]
  (let [top (hz->mel top-hz)
        bin (fn [i] (long (Math/floor (double (/ (* (inc n) (mel->hz (/ (* top i) (inc filters))))
                                                 rate)))))]
    (mapv (fn [[lo mid hi]]
            {:start   lo
             :weights (double-array (map #(if (< % mid)
                                            (/ (- % lo) (double (- mid lo)))
                                            (/ (- hi %) (double (- hi mid))))
                                         (range lo hi)))})
          (partition 3 1 (map bin (range (+ filters 2)))))))

(defn hamming
  "Hamming window of n weights."
  ^doubles [^long n]
  (double-array (map #(- 0.54 (* 0.46 (Math/cos (/ (* 2.0 Math/PI %) (dec n)))))
                     (range n))))

(defn log-mel!
  "Log energy through each filter of an FFTW spectrum."
  ^doubles [^doubles out filterbank ^doubles spectrum]
  (doseq [[m {:keys [start weights]}] (map-indexed vector filterbank)
          :let [^doubles weights weights]]
    (aset out (int m)
          (Math/log (max 1e-10 (loop [j 0 acc 0.0]
                                 (if (< j (alength weights))
                                   (recur (inc j)
                                          (+ acc (* (aget weights j)
                                                    (aget spectrum (* 2 (+ (long start) j))))))
                                   acc))))))
  out)

(def window
  "Hamming window for one frame."
  (hamming frame-size))

(def filterbank
  "Mel filters for RAVDESS frames."
  (mel-filterbank mel-count fft-size 48000 24000))

(def flags
  "FFTW planning flags."
  (int (bit-or fftw3/FFTW_ESTIMATE fftw3/FFTW_UNALIGNED)))

(def fft-plan
  "FFTW plan: real frame to complex spectrum."
  (with-open [in (DoublePointer. (long fft-size))
              out (DoublePointer. (long (+ fft-size 2)))]
    (fftw3/fftw_plan_dft_r2c_1d (int fft-size) in out flags)))

(def acf-plan
  "FFTW plan: power spectrum to autocorrelation."
  (with-open [in (DoublePointer. (long (+ fft-size 2)))
              out (DoublePointer. (long fft-size))]
    (fftw3/fftw_plan_dft_c2r_1d (int fft-size) in out flags)))

(def min-lag
  "Shortest pitch period: 500 Hz."
  96)

(def max-lag
  "Longest pitch period: 60 Hz."
  800)

(def voicing
  "Least share of a voiced frame."
  0.3)

(defn power-spectrum!
  "Squared magnitudes, in place."
  ^doubles [^doubles spectrum]
  (dotimes [k (quot (alength spectrum) 2)]
    (let [re (aget spectrum (* 2 k))
          im (aget spectrum (inc (* 2 k)))]
      (aset spectrum (* 2 k) (+ (* re re) (* im im)))
      (aset spectrum (inc (* 2 k)) 0.0)))
  spectrum)

(defn frame-pitch
  "Pitch in Hz, 0.0 if unvoiced."
  ^double [^doubles acf]
  (let [lag (loop [i (long min-lag) best (long min-lag)]
              (if (<= i (long max-lag))
                (recur (inc i) (if (> (aget acf i) (aget acf best)) i best))
                best))]
    (if (> (aget acf lag) (* (double voicing) (aget acf 0)))
      (/ 48000.0 lag)
      0.0)))

(def dct-plan
  "FFTW plan: DCT-II of the log mel energies."
  (with-open [in (DoublePointer. (long mel-count))
              out (DoublePointer. (long mel-count))]
    (fftw3/fftw_plan_r2r_1d (int mel-count) in out (int fftw3/FFTW_REDFT10) flags)))

(def image-mels
  "Mel bands in a CNN image."
  64)

(def image-filterbank
  "Finer mel filters for the CNN."
  (mel-filterbank image-mels fft-size 48000 24000))

(defn spectral-frames
  "MFCCs, pitch, log-mel per frame."
  [^doubles xs]
  (with-open [in (doto (DoublePointer. (long fft-size)) (.put (double-array fft-size)))
              out (DoublePointer. (long (+ fft-size 2)))
              acf-out (DoublePointer. (long fft-size))
              mel (DoublePointer. (long mel-count))
              cepstrum (DoublePointer. (long mel-count))]
    (let [frame (double-array frame-size)
          spectrum (double-array (+ fft-size 2))
          acf (double-array fft-size)
          energies (double-array mel-count)]
      (mapv (fn [start]
              (dotimes [i frame-size]
                (aset frame i (* (aget ^doubles window i) (aget xs (+ (long start) i)))))
              (.put in frame)
              (fftw3/fftw_execute_dft_r2c fft-plan in out)
              (.get out spectrum)
              (.put out (power-spectrum! spectrum))
              (fftw3/fftw_execute_dft_c2r acf-plan out acf-out)
              (.get acf-out acf)
              (.put mel (log-mel! energies filterbank spectrum))
              (fftw3/fftw_execute_r2r dct-plan mel cepstrum)
              (let [coefficients (double-array mfcc-count)]
                (.get cepstrum coefficients)
                [coefficients
                 (frame-pitch acf)
                 (log-mel! (double-array image-mels) image-filterbank spectrum)]))
            (frame-starts frame-size frame-step (alength xs))))))

(defn columns
  "Columns of rows, zeros if none."
  [width rows]
  (if (empty? rows)
    (repeat width [0.0])
    (apply map vector rows)))

(defn column-stats
  "Mean and std of each column, zeros if no rows."
  [width rows]
  (let [cs (columns width rows)]
    {:mean (mapv average cs)
     :std  (mapv std-dev cs)}))

;; all features

(def part-count
  "Beginning, middle and end."
  3)

(defn part-means
  "Column means of each consecutive part."
  [width n rows]
  (let [size (count rows)]
    (vec (mapcat #(map average (columns width (subvec rows (quot (* % size) n)
                                                      (quot (* (inc %) size) n))))
                 (range n)))))

(def image-frames
  "Frames in an image, every second."
  150)

(defn middle-frames
  "Middle 3 seconds, edge frames repeated."
  [frames]
  (let [n (count frames)
        start (quot (- n (* 2 image-frames)) 2)]
    (mapv #(get frames (max 0 (min (dec n) (+ start (* 2 %)))) (double-array image-mels))
          (range image-frames))))

(defn features
  "Loudness, zcr, their change, and MFCC statistics."
  [^doubles xs]
  (let [length (alength xs)
        frame-loudness (frame-values rms xs)
        spectral (spectral-frames xs)
        frames (mapv first spectral)
        cepstra (column-stats mfcc-count frames)
        voiced (filterv pos? (map second spectral))]
    {:loudness     (rms xs 0 length)
     :zcr          (crossing-rate xs 0 length)
     :loudness-std (std-dev frame-loudness)
     :zcr-std      (std-dev (frame-values crossing-rate xs))
     :peak         (peak frame-loudness)
     :mfcc-mean    (:mean cepstra)
     :mfcc-std     (:std cepstra)
     :mfcc-parts   (part-means mfcc-count part-count frames)
     :log-mel      (middle-frames (mapv peek spectral))
     :pitch-mean   (if (seq voiced) (average voiced) 0.0)
     :pitch-std    (if (seq voiced) (std-dev voiced) 0.0)}))

;; nearest centroid

(defn centroid
  "Average loudness and zcr of a group of recordings."
  [recordings]
  {:loudness (average (map :loudness recordings))
   :zcr      (average (map :zcr recordings))})

(defn centroids
  "One centroid per emotion."
  [recordings]
  (update-vals (group-by :emotion recordings) centroid))

(defn distance
  "Distance between two recordings by their features."
  [a b]
  (Math/hypot (- (:loudness a) (:loudness b)) (- (:zcr a) (:zcr b))))

(defn predict
  "Emotion whose centroid is closest to the recording."
  [emotion-centroids recording]
  (key (apply min-key #(distance recording (val %)) emotion-centroids)))

(defn evaluate
  "Actual and predicted emotion for each test recording."
  [train test]
  (let [emotion-centroids (centroids train)]
    (map (fn [recording]
           {:actual    (:emotion recording)
            :predicted (predict emotion-centroids recording)})
         test)))

;; results

(defn accuracy
  "Share of correct predictions."
  [results]
  (double (/ (count (filter #(= (:actual %) (:predicted %)) results))
             (count results))))

(defn confusion-matrix
  "How many times each actual emotion was predicted as each emotion."
  [results]
  (frequencies (map (juxt :actual :predicted) results)))

(defn emotion-accuracy
  "Accuracy for each emotion separately."
  [results]
  (update-vals (group-by :actual results) accuracy))

(defn summary
  "Main numbers of one run."
  [centroid-results network-results]
  {:centroid-accuracy   (accuracy centroid-results)
   :network-accuracy    (accuracy network-results)
   :network-per-emotion (emotion-accuracy network-results)})

;; network data

(def emotion-order
  [:neutral :calm :happy :sad :angry :fearful :disgust :surprised])

(defn emotion-index
  "Emotion to number 0-7."
  [emotion]
  (.indexOf emotion-order emotion))

(defn index->emotion
  "Number 0-7 to emotion."
  [index]
  (get emotion-order index))

(defn best-emotion
  "Most probable emotion."
  [probabilities]
  (index->emotion (apply max-key probabilities (range (count probabilities)))))

(def feature-keys
  [:loudness :zcr :loudness-std :zcr-std :peak :mfcc-mean :mfcc-std
   :pitch-mean :pitch-std :mfcc-parts])

(defn feature-vector
  "All features as one flat vector."
  [recording]
  (vec (flatten (map recording feature-keys))))

(defn feature-stats
  "Mean and std of each feature."
  [rows]
  (let [columns (apply map vector rows)]
    {:means (mapv average columns)
     :stds  (mapv std-dev columns)}))

(defn normalize
  "Scales features to mean 0, std 1."
  [stats row]
  (mapv (fn [x m s] (if (zero? s) 0.0 (/ (- x m) s)))
        row (:means stats) (:stds stats)))

(defn average-voice
  "Mean of many voices' stats."
  [voices]
  {:means (mean-row (map :means voices))
   :stds  (mean-row (map :stds voices))})

(defn blend
  "Voice from n sentences, mixed with the average."
  [n weight voice average]
  (let [share (/ n (double (+ n weight)))
        mix #(+ (* share %1) (* (- 1.0 share) %2))]
    (merge-with #(mapv mix %1 %2) voice average)))