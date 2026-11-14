import pygame
import os
import edge_tts
import asyncio

async def speech(text):
    filename = "speech.mp3"
    pygame.init()
    # stop any currently playing audio
    pygame.mixer.music.stop()

    communicate = edge_tts.Communicate(
        text,
        voice="en-GB-RyanNeural",
        rate="+7%",
        pitch="-2Hz"
    )

    await communicate.save(filename)

    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        await asyncio.sleep(0.1)

    # IMPORTANT: release file lock
    pygame.mixer.music.unload()

    # optional cleanup (prevents lock buildup)
    try:
        os.remove(filename)
    except:
        pass

def say(text):
    print(text)
    asyncio.run(speech(text))