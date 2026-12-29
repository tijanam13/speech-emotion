(ns speech-emotion.compat
  "Lets clojure-sound use the newer commons."
  (:require [uncomplicate.commons.core]))

(defn close!
  "Closes a sound resource."
  [^java.lang.AutoCloseable resource]
  (.close resource))

(intern 'uncomplicate.commons.core 'close! close!)