# NeuroTrace academic demonstration

## Before the session

From the repository root, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1` and open the printed frontend URL. Confirm the launcher reports architecture v1, preprocessing v2, and a matching evaluation report. Select a dedicated demo student through **Student profile**. Keep expression analysis disabled.

## Live walkthrough

1. Open **Kids Playground**, pick **A**, and choose **Calibrate camera**. Allow browser camera access. Follow the four targets and point out the fingertip cursor in pen-up. Show the camera gesture menu and tracking diagnostics.
2. Draw **A** in separate strokes. Bend your finger between strokes and briefly move it out of frame. Watch the pen lift. A mouse or touchscreen can complete the same exercise if the camera fails.
3. Submit the drawing. Expand **Detailed analysis** to show the predicted class and its CNN confidence alongside the separate geometric quality score.
4. Retry without the crossbar. Compare the completeness score and the feedback with the first attempt. Show the missing segment on the correction overlay.
5. Select **Inspect in Vision Lab** to retain the drawing, or use a reference sample. Select **Both classes** in the saliency menu and inspect. Walk through the 28 × 28 input, convolutional maps, pooling output, dense units, top-five predictions, and the distinction between saliency and geometric overlays.
6. In **Robustness Laboratory**, remove a stroke segment or rotate a drawing. Compare structure, completeness, quality, and confidence at a fixed seed. Open **Model Evaluation** to show the held-out split and the synthetic robustness report.
7. Open **Supervisor Dashboard** and select the demo student. Compare the attempts and explain scoring versions, observed interaction difficulty, and tracking interruptions. These measurements describe observable drawing and camera behavior.

## Manual webcam check

Test both hands in the room and lighting you will use. Check the cursor against your finger at the four calibration points. Try point/bend, pinch/release, and continuous mode with its manual ink switch. Leave and re-enter the frame during a stroke and confirm a new stroke starts. Turn the camera off and check the device indicator. Repeat with permission denied, then confirm pointer drawing and submission still work.

The held-out dataset combines EMNIST Letters and synthetic shapes. High confidence on invalid synthetic inputs is possible. Demonstrate recognition confidence, geometric correctness, and child-facing feedback as separate results.
