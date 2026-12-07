# Rock-Paper-Scissors Minus One

A Python-based robotic system designed to play **Rock-Paper-Scissors Minus One (RPS-M1)** against a human opponent using computer vision, custom decision-making algorithms, machine learning, and servo-controlled robotic fingers.

The project combines computer vision, game theory, algorithm development, and robotic control to develop a system capable of identifying an opponent's gestures and selecting moves strategically.

Project Status: In Development

## 1. Project Overview

Rock-Paper-Scissors Minus One is a variation of traditional rock-paper-scissors in which both players initially display two hands, each representing rock, paper, or scissors. After revealing their initial gestures, both players remove one hand, leaving one final gesture to determine the winner.

The objective of this project is to design and implement a robotic system that can:

- Recognize an opponent's two hand gestures using computer vision.
- Analyze the available gestures and select a move using a custom decision-making algorithm.
- Evaluate the outcome of each round.
- Control a servo-driven robotic hand to physically display the selected gesture.
- Track game outcomes to evaluate and improve the strategy.

## 2. System Architecture

The project is divided into independent modules:

| File | Purpose |
|---|---|
| `main.py` | Coordinates gameplay and communication between modules |
| `vision.py` | Detects and classifies the opponent's hand gestures |
| `strategy.py` | Implements the decision-making algorithm |
| `hand.py` | Controls robotic finger positions and gestures |
| `speech.py` | Handles speech and audio output |
| `tests/test_strategy.py` | Tests the decision-making algorithm |
| `tests/test_vision.py` | Tests gesture recognition |

### Program Workflow

1) webcam/cv -> strategy/ML algorithm -> response decision -> motor program 

## 3. Technologies

- **Python:** Primary programming language
- **OpenCV:** Webcam capture and image processing
- **MediaPipe:** Hand landmark detection
- **Git / GitHub:** Version control and project documentation

## 4. Decision-Making Algorithm



## 5. Robotic Hand Design

The robotic hands were designed to have four independent tendon driven fingers (index, middle, ring, and thumb). As the hands only needed to perform gestures and not grab things, having motors in each joint was deemed unnecessary and outside the scope of this project. 

Each finger will feature a tendon attached to the tip of the finger, wrapped outside around a pulley network at each joint, and attached to a servo motor in the based of the hand. 

See attached Solidworks parts, drawings, and assemblies. 

## 6. Installation and Usage

### Requirements

- Python
- Webcam
- OpenCV
- ?MediaPipe
- Compatible servo-control hardware for physical operation

### Installation

Clone repository:

```bash
git clone https://github.com/rileyspotatoes/rock-paper-scissors-m1.git
cd rock-paper-scissors-m1
```

Install  computer vision dependencies:

```bash
python -m pip install opencv-python mediapipe
```

Additional hardware-specific dependencies may be required.

### Running the Project

From the project root (after `pip install -r requirements.txt`):

```bash
py -m game
python main.py sample_images/sample_1.jpg
```

`py -m game` opens the pygame UI (upload a photo, live webcam, or vs computer). `python main.py` prints advice in the terminal for one image — pass any path to your four-hand photo. Full report + notebook details are in `AISE_3350A_FINAL_REPORT.ipynb`.

## 7. Testing and Evaluation

- Percent accuracy of gesture recognition
- Servo calibration and gesture completion
- Correct response is shown

## 8. Future Development

- Strategy/logic
- ML model type and infrastructure
- Solidworks models
- Develop CV program
- 

## 9. Project Documentation

Resources: 
https://pmc.ncbi.nlm.nih.gov/articles/PMC11201696/

Additional documentation will include:

- Algorithm design and mathematical justification
- Mechanical design and CAD models
- Hardware configuration and wiring
- Testing methodology and experimental results
- Project limitations and potential improvements

---

**Project Status:** Under active development.
