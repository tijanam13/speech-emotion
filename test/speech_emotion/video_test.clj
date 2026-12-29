(ns speech-emotion.video-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.core :as core]
            [speech-emotion.final-model :as final-model]
            [speech-emotion.video :refer :all]
            [speech-emotion.whisper :as whisper])
  (:import (java.io File)
           (java.nio ByteBuffer)
           (org.bytedeco.javacv FFmpegFrameRecorder Frame)))

(defn temp-path
  "Path for a temporary video."
  []
  (str (File/createTempFile "video" ".mp4")))

(defn black-video!
  "One second of black images, returns its path."
  []
  (let [path (temp-path)
        frame (Frame. 320 240 Frame/DEPTH_UBYTE 3)
        ^ByteBuffer image (aget (.-image frame) 0)]
    (.put image 0 (byte-array (.capacity image)))
    (with-open [recorder (doto (FFmpegFrameRecorder. path 320 240 0)
                           (.setFormat "mp4")
                           (.setFrameRate 25.0)
                           (.start))]
      (dotimes [_ 25]
        (.record recorder frame)))
    path))

(defn white-pixels
  "Number of bright values in each image."
  [path]
  (with-open [video (open-video path)]
    (loop [counts []]
      (if-let [frame (.grabImage video)]
        (let [^ByteBuffer image (aget (.-image frame) 0)]
          (recur (conj counts (count (filter #(> (bit-and 255 (.get image (int %))) 200)
                                             (range (.limit image)))))))
        counts))))

(facts "about join-videos!"
       (let [out (temp-path)]
         (join-videos! [(black-video!) (black-video!)] out)
         (count (white-pixels out)) => 50))

(facts "about draw-cues!"
       (let [out (temp-path)
             cues [{:emotion :angry :confidence 0.9 :start 0 :end 0.5}]]
         (draw-cues! (black-video!) out cues)
         (let [counts (white-pixels out)]
           (count counts)                            => 25
           (map #(pos? (nth counts %)) [0 12 13 24]) => [true true false false])))

(facts "about video-cues"
       (with-redefs [core/media-samples (fn [_] :sound)
                     whisper/transcribe (fn [_] [:sentence])
                     final-model/sentence-cues vector
                     final-model/sound-cues list]
         (with-redefs [whisper/available? (constantly true)]
           (video-cues "a.mp4") => [:sound [:sentence]])
         (with-redefs [whisper/available? (constantly false)]
           (video-cues "a.mp4") => [:sound])))