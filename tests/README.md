# Active mapless tests

`python -m pytest -q tests` checks kinematics, raycasting, collision, reset, rewards, terminal/truncation, actual world and Gymnasium adapter. Stage B local result: 6 passed, 1 skipped (missing Gymnasium). Install `requirements-test.txt` in the local project virtual environment. All tests, including actual world and Gymnasium, must pass before Stage C. Run check_env on the actual maze too; log actual outputs. No historical test discovery.
