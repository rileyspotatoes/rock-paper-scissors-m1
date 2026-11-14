
from CPS_Stuff.speech import say

# Uncomment on Raspberry Pi with servo hardware configured
# from adafruit_servokit import ServoKit
# kit = ServoKit(channels=16)

class Hand:
    def __init__(self):
        self.fingers_list = {
            'thumb': 0,
            'index': 1,
            'middle': 2,
            'ring': 3
        }

    def finger_position(self, finger, position):
        servo = self.fingers_list[finger]

        if position == 'CLOSED':
            angle = 0  # calibrate
        elif position == 'OPEN':
            angle = 90  # calibrate
        else:
            raise ValueError("Invalid finger position")

        print(f"Servo {servo} -> {angle}°")

        # Actual servo control:
        # kit.servo[servo].angle = angle

    def gesture(self, gesture):
        gestures = {
            'rock': {
                'thumb': 'CLOSED',
                'index': 'CLOSED',
                'middle': 'CLOSED',
                'ring': 'CLOSED'
            },
            'paper': {
                'thumb': 'OPEN',
                'index': 'OPEN',
                'middle': 'OPEN',
                'ring': 'OPEN'
            },
            'scissors': {
                'thumb': 'CLOSED',
                'index': 'OPEN',
                'middle': 'OPEN',
                'ring': 'CLOSED'
            }
        }

        if gesture not in gestures:
            say("Please stop cheating. Choose rock, paper, or scissors.")
            raise ValueError("Invalid gesture")
        if gesture in gestures:
            say("I, played " + gesture)
            for finger, position in gestures[gesture].items():
                self.finger_position(finger, position)
