(ns speech-emotion.final-model-test
  (:require [clojure.string :as str]
            [midje.sweet :refer :all]
            [speech-emotion.analysis :as analysis]
            [speech-emotion.core :as core]
            [speech-emotion.crema-d :as crema-d]
            [speech-emotion.final-model :refer :all]
            [speech-emotion.network :as network]
            [speech-emotion.onnx :as onnx])
  (:import (java.nio.file Files)
           (java.nio.file.attribute FileAttribute)))

(def recordings
  "Two easy emotions, one number each."
  (for [[emotion number] [[:sad -1.0] [:angry 1.0]] _ (range 5)]
    {:actor 1 :emotion emotion :vector [number]}))

(facts "about models"
       (map #(% #'core/max-epochs) models) => [70 16]
       (map #(% #'core/seeds) models)      => [[42 7 2026] [42 7 2026]])

(facts "about weights-file"
       (with-redefs [core/model :cnn] (weights-file 7)) => "model/cnn-7.onnx")

(defn difference
  "Largest gap between LibTorch and Diamond."
  [net inputs]
  (let [path (str (java.io.File/createTempFile "network" ".onnx"))
        rows (repeatedly 3 (fn [] (vec (repeatedly inputs rand))))]
    (export! net inputs path)
    (apply max (map #(Math/abs (- (double %1) (double %2)))
                    (flatten (network/probabilities net (network/float-tensor rows)))
                    (flatten (onnx/probabilities path rows))))))

(facts "about blended-vectors"
       (let [temp (str (Files/createTempDirectory "voice" (make-array FileAttribute 0)))]
         (with-redefs [core/model :mlp
                       core/input-rows (comp vector vector :x)
                       folder temp
                       voice-weight 2]
           (spit (voice-file) {:means [0.0] :stds [3.0]})
           (map (comp vec :vector) (blended-vectors [{:x 2.0} {:x 4.0}])) => [[0.25] [1.25]])))

(facts "about export!"
       (with-redefs [core/model :mlp]
         (difference (network/make-network 72 64 8) 72))  => (roughly 0.0 1e-5)
       (with-redefs [core/model :cnn]
         (difference (network/make-cnn 150 64 8) 9600)) => (roughly 0.0 1e-5))

(facts "about train-and-save! and model-probabilities"
       (let [temp (str (Files/createTempDirectory "model" (make-array FileAttribute 0)))
             settings {#'core/model :mlp #'core/seeds [1 2] #'core/max-epochs 200}]
         (with-redefs [crema-d/extract (fn [rs & _] rs)
                       folder temp
                       scale-file (str temp "/scale.edn")]
           (str/includes? (with-out-str (train-and-save! recordings settings)) "mlp-2.onnx") => true
           (map analysis/best-emotion
                (model-probabilities [{:vector [-1.0]} {:vector [1.0]}] settings))
           => [:sad :angry])))

(facts "about sound-cues"
       (let [sad [0.0 0.0 0.0 1.0]
             loud (repeat (* 4 48000) 0.5)
             silence (repeat (* 4 48000) 0.0)
             part-count (atom 0)]
         (with-redefs [model-probabilities (fn [rs _]
                                             (reset! part-count (count rs))
                                             (map (constantly sad) rs))]
           (map (juxt :emotion :start) (sound-cues (double-array (concat loud silence))))
           => [[:sad 0]]
           @part-count => 4)))

(facts "about sentence-cues"
       (let [lengths (atom nil)]
         (with-redefs [mean-probabilities (fn [sounds]
                                            (reset! lengths (map count sounds))
                                            [[0.0 0.0 0.1 0.9]])]
           (sentence-cues (double-array 192000) [{:start 1.5 :end 2.0 :words "Hi."}])
           => [{:start 1.5 :end 2.0 :words "Hi." :emotion :sad :confidence 0.9}]
           @lengths => [120000])))