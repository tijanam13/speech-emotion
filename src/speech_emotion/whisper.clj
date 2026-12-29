(ns speech-emotion.whisper
  "Speech to text: Whisper on Diamond ONNX."
  (:require [charred.api :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [speech-emotion.core :as core]
            [speech-emotion.onnx :refer [float-memory model-bytes run-session! zero-tensors]]
            [uncomplicate.commons.core :refer [info release with-release]]
            [uncomplicate.diamond.internal.onnxrt.core :as onnx])
  (:import (java.util Arrays)
           (org.bytedeco.javacpp LongPointer Pointer)))

(def folder
  "Where the Whisper files are."
  "whisper")

(def rate
  "Whisper's samples per second."
  16000)

(def part-seconds
  "Length of sound Whisper hears at once."
  30)

(def max-tokens
  "Upper limit of tokens for one part."
  224)

;; tokens

(def byte-chars
  "Character that stands for each byte."
  (let [visible (set (concat (range 33 127) (range 161 173) (range 174 256)))
        others (remove visible (range 256))]
    (merge (zipmap visible (map char visible))
           (zipmap others (map char (range 256 512))))))

(defn read-tokenizer
  "Token texts and special token numbers."
  [json-text]
  (let [{:strs [model added_tokens]} (json/read-json json-text)
        special (into {} (map (juxt #(% "content") #(% "id")) added_tokens))]
    {:texts           (into {} (map (fn [[text id]] [id text])) (model "vocab"))
     :end             (special "<|endoftext|>")
     :first-timestamp (inc (special "<|notimestamps|>"))
     :prompt          (conj (mapv special ["<|startoftranscript|>" "<|en|>" "<|transcribe|>"])
                            (inc (special "<|notimestamps|>")))}))

(def char-bytes
  "Byte for each stand-in character."
  (into {} (map (fn [[b c]] [c b])) byte-chars))

(defn words
  "Tokens as readable text."
  [{:keys [texts]} tokens]
  (let [bytes (map #(unchecked-byte (char-bytes %)) (mapcat texts tokens))]
    (str/trim (String. (byte-array bytes) "UTF-8"))))

(defn sentences
  "Text between timestamps, times in seconds."
  [{:keys [end first-timestamp] :as tokenizer} tokens seconds]
  (->> (concat (drop-while #(< % first-timestamp) tokens) [(+ first-timestamp (* 50 seconds))])
       (remove #(= end %))
       (partition-by #(>= % first-timestamp))
       (partition 3 2)
       (map (fn [[before spoken after]]
              {:start (* 0.02 (- (last before) first-timestamp))
               :end   (min seconds (* 0.02 (- (first after) first-timestamp)))
               :words (words tokenizer spoken)}))
       (remove #(or (str/blank? (:words %)) (>= (:start %) seconds)))))

(defn best-index
  "Position of the highest score in a range."
  ^long [^floats scores ^long from ^long to]
  (loop [i from best from]
    (if (< i to)
      (recur (inc i) (if (> (aget scores i) (aget scores best)) i best))
      best)))

(defn time-wins?
  "Are times together likelier than the word?"
  [^floats scores ^long word ^long from]
  (< 1.0 (loop [i from sum 0.0]
           (if (< i (alength scores))
             (recur (inc i) (+ sum (Math/exp (- (aget scores i) (aget scores word)))))
             sum))))

(defn next-token
  "Next word, end or time, by Whisper's rules."
  [{:keys [end first-timestamp]} tokens ^floats scores]
  (let [[before token] (take-last 2 tokens)
        time? (>= token first-timestamp)
        opened? (and time? (>= before end))
        closed? (and time? (not opened?))
        word (best-index scores (if closed? end 0) (inc end))
        from (cond-> (apply max tokens) (not closed?) inc)]
    (if (and (not opened?) (time-wins? scores word from))
      (best-index scores from (alength scores))
      word)))

;; network

(defn renamed
  "Tensors with one name part replaced."
  [tensors from to]
  (update-keys tensors #(str/replace % from to)))

(defn starting-with
  "Tensors whose names start with the text."
  [tensors text]
  (into {} (filter #(str/starts-with? (key %) text)) tensors))

(defn listen
  "Adds tokens until the end one."
  [{:keys [prompt end] :as tokenizer} scores-after]
  (loop [i 0 tokens prompt]
    (let [scores (scores-after i (tokens i))
          tokens (if (= (inc i) (count tokens))
                   (conj tokens (next-token tokenizer tokens scores))
                   tokens)]
      (if (or (= end (peek tokens)) (= max-tokens (count tokens)))
        tokens
        (recur (inc i) tokens)))))

(defn decoder-step
  "Function from place and token to scores."
  [decoder runner cross inputs outputs]
  (let [token (LongPointer. ^Pointer (onnx/mutable-data (inputs "input_ids")))
        position (LongPointer. ^Pointer (onnx/mutable-data (inputs "position")))
        logits (float-memory (outputs "logits"))
        scores (float-array (apply * (get-in (info decoder :output) ["logits" :shape])))
        caches [(starting-with inputs "self")
                (renamed (starting-with outputs "present") "present" "self")]]
    (fn [i number]
      (let [[now next] (if (even? i) caches (rseq caches))]
        (.put token (long number))
        (.put position (long i))
        (run-session! decoder runner (merge inputs cross now)
                      (merge outputs (renamed next "self" "present")))
        (.get logits scores)
        scores))))

(defn part-tokens
  "Tokens Whisper hears in one part."
  [tokenizer encoder decoder ^floats sound]
  (let [audio (zero-tensors (info encoder :input))
        cross (zero-tensors (info encoder :output))
        inputs (zero-tensors (info decoder :input))
        outputs (zero-tensors (info decoder :output))]
    (.put (float-memory (audio "audio")) sound)
    (with-release [encode (onnx/runner* encoder)
                   decode (onnx/runner* decoder)]
                  (run-session! encoder encode audio cross)
                  (let [tokens (listen tokenizer (decoder-step decoder decode cross inputs outputs))]
                    (run! release (mapcat vals [audio cross inputs outputs]))
                    tokens))))

(defn part
  "30 s of sound from a second, zeros after the end."
  ^floats [^doubles samples offset]
  (let [from (long (* rate offset))]
    (float-array (Arrays/copyOfRange samples (int from) (int (+ from (* rate part-seconds)))))))

(defn all-sentences
  "Hears 30 s at once, a cut sentence again."
  [hear seconds]
  (loop [offset 0.0 found []]
    (let [left (- seconds offset)
          heard (hear offset (min left part-seconds))
          more? (> left part-seconds)
          cut (when (and more? (next heard)) (last heard))
          found (into found
                      (map #(-> % (update :start + offset) (update :end + offset)))
                      (if cut (butlast heard) heard))]
      (if more?
        (recur (+ offset (if cut (:start cut) part-seconds)) found)
        found))))

(defn available?
  "Are the Whisper files downloaded?"
  []
  (.exists (io/file folder "tokenizer.json")))

(defn transcribe
  "Sentences of a video with their times."
  [path]
  (let [tokenizer (read-tokenizer (slurp (io/file folder "tokenizer.json")))
        samples (core/media-samples path rate)
        seconds (/ (alength ^doubles samples) (double rate))]
    (with-release [env (onnx/environment)
                   options (onnx/options)
                   encoder-bytes (model-bytes (str folder "/encoder_fp32.onnx"))
                   decoder-bytes (model-bytes (str folder "/decoder_q8.onnx"))
                   encoder (onnx/session env encoder-bytes options)
                   decoder (onnx/session env decoder-bytes options)]
                  (all-sentences (fn [offset length]
                                   (sentences tokenizer
                                              (part-tokens tokenizer encoder decoder (part samples offset))
                                              length))
                                 seconds))))