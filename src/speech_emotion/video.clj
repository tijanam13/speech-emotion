(ns speech-emotion.video
  "Draws emotion subtitles on a video."
  (:require [clojure.string :as str]
            [speech-emotion.core :as core]
            [speech-emotion.final-model :as final-model]
            [speech-emotion.subtitles :as subtitles]
            [speech-emotion.whisper :as whisper])
  (:import (java.io File)
           (org.bytedeco.ffmpeg.global avcodec avutil)
           (org.bytedeco.javacpp PointerScope)
           (org.bytedeco.javacv FFmpegFrameGrabber FFmpegFrameRecorder Frame
                                OpenCVFrameConverter$ToMat)
           (org.bytedeco.opencv.global opencv_imgproc)
           (org.bytedeco.opencv.opencv_core Mat Point Scalar)))

(defn open-video
  "Started reader of a video file."
  ^FFmpegFrameGrabber [^String path]
  (doto (FFmpegFrameGrabber. path) (.start)))

(defn new-recorder
  "Started MP4 recorder, same size and sound."
  ^FFmpegFrameRecorder [^String path ^FFmpegFrameGrabber video]
  (doto (FFmpegFrameRecorder. path (.getImageWidth video) (.getImageHeight video)
                              (.getAudioChannels video))
    (.setFormat "mp4")
    (.setVideoCodec avcodec/AV_CODEC_ID_H264)
    (.setAudioCodec avcodec/AV_CODEC_ID_AAC)
    (.setVideoBitrate 4000000)
    (.setFrameRate (.getFrameRate video))
    (.setSampleRate (.getSampleRate video))
    (.start)))

(defn copy-frames!
  "Records all frames, images changed first."
  [^FFmpegFrameGrabber video ^FFmpegFrameRecorder recorder change!]
  (loop []
    (when-let [frame (.grab video)]
      (when (.-image frame)
        (change! frame))
      (.record recorder frame)
      (recur))))

(defn join-videos!
  "Records videos one after another."
  [paths ^String out]
  (with-open [recorder (with-open [video (open-video (first paths))]
                         (new-recorder out video))]
    (doseq [path paths]
      (with-open [video (open-video path)]
        (copy-frames! video recorder identity)))))

(defn draw-text!
  "White text with black edges, bottom center."
  [^OpenCVFrameConverter$ToMat converter ^Frame frame ^String text]
  (let [^Mat image (.convert converter frame)
        font opencv_imgproc/FONT_HERSHEY_SIMPLEX
        height (.-imageHeight frame)
        scale (/ height 600.0)]
    (with-open [_ (PointerScope.)]
      (doseq [[i ^String line] (map-indexed vector (reverse (subtitles/wrap 48 text)))
              :let [size (opencv_imgproc/getTextSize line font scale 2 (int-array 1))
                    origin (Point. (quot (- (.-imageWidth frame) (.width size)) 2)
                                   (- height (quot (* height (inc i)) 15)))]
              [color thickness] [[0.0 8] [255.0 2]]]
        (opencv_imgproc/putText image line origin font scale
                                (Scalar. color color color 0.0)
                                (max 1 (Math/round (* thickness scale)))
                                opencv_imgproc/LINE_AA false)))))

(defn draw-cues!
  "Copy of a video with subtitles drawn."
  [in out cues]
  (with-open [video (open-video in)
              recorder (new-recorder out video)
              converter (OpenCVFrameConverter$ToMat.)]
    (copy-frames! video recorder
                  (fn [^Frame frame]
                    (when-let [text (subtitles/text-at cues (/ (.-timestamp frame) 1e6))]
                      (draw-text! converter frame text))))))

(defn video-cues
  "Sentences with emotions, or emotions alone."
  [path]
  (let [samples (core/media-samples path)
        sentences (when (whisper/available?)
                    (whisper/transcribe path))]
    (if (seq sentences)
      (final-model/sentence-cues samples sentences)
      (final-model/sound-cues samples))))

(defn -main
  [out & videos]
  (avutil/av_log_set_level avutil/AV_LOG_ERROR)
  (let [in (if (next videos)
             (str (File/createTempFile "joined" ".mp4"))
             (first videos))]
    (when (next videos)
      (join-videos! videos in))
    (let [cues (video-cues in)]
      (spit (str/replace out #"\.mp4$" ".srt") (subtitles/srt cues))
      (draw-cues! in out cues)
      (println (subtitles/srt cues))))
  (shutdown-agents))