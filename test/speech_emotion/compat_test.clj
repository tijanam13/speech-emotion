(ns speech-emotion.compat-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.compat :refer :all]))

(facts "about close!"
       (let [closed (atom false)]
         (close! (reify java.io.Closeable
                   (close [_] (reset! closed true))))
         @closed => true
         (identical? close! @(ns-resolve 'uncomplicate.commons.core 'close!)) => true))