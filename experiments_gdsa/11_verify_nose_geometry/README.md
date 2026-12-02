# Experiment 11: Verify Nose Geometry

This experiment does not rediscover directions. It selects candidates from
Experiment 10 using selection metrics only, freezes that choice, and evaluates
them on new identities. Dlib landmarks measure normalized nose width, nose
length, eye aperture, and mouth aperture across the traversal. Detection
failures are retained in the manifest and excluded rather than replaced by
synthetic landmarks.

The experiment validates geometry and nuisance slopes; it does not modify
Experiment 10 or overwrite any prior output.

