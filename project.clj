(defproject speech-emotion "0.1.0-SNAPSHOT"
  :description "Speech emotion recognition with neural networks"
  :url "https://github.com/tijanam13/speech-emotion"
  :license {:name "EPL-2.0" :url "https://www.eclipse.org/legal/epl-2.0/"}
  :dependencies [[org.clojure/clojure "1.12.8"]
                 [org.uncomplicate/clojure-sound "0.3.0"]
                 [uncomplicate/commons "0.23.0"]
                 [org.uncomplicate/diamond-onnxrt "0.30.0"]
                 [com.cnuernber/charred "1.042"]
                 [org.bytedeco/pytorch-platform "2.13.0-1.5.14"]
                 [org.bytedeco/fftw-platform "3.3.11-1.5.14"]
                 [org.bytedeco/javacv "1.5.14"]
                 [org.bytedeco/ffmpeg-platform "8.1.2-1.5.14"]
                 [org.bytedeco/opencv-platform "4.14.0-1.5.14"]]
  :main ^:skip-aot speech-emotion.core
  :target-path "target/%s"
  :jvm-opts ["--enable-native-access=ALL-UNNAMED"
             "--sun-misc-unsafe-memory-access=allow"]
  :profiles {:dev     {:dependencies [[midje "1.10.10"]]
                       :plugins      [[lein-midje "3.2.2"]]}
             :uberjar {:aot      :all
                       :jvm-opts ["-Dclojure.compiler.direct-linking=true"]}})