class AILandmarkDetector:
    # Integration point only. A validated model and weights are not bundled.
    # Future detect(image) must return landmark pixel coordinates and confidence.
    @property
    def available(self):
        return False

    def detect(self, image):
        raise NotImplementedError("No trained landmark model installed; use manual placement.")
