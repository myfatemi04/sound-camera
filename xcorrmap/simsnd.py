import numpy as np

class SimulatedScene:
	def __init__(self, sound_sources, frames_per_distance):
		self.sound_sources = sound_sources
		self.frames_per_distance = frames_per_distance
	
	def record(self, x, y, frame_start, frame_end):
		recording = np.zeros((frame_end - frame_start,))
		
		for (source_x, source_y, generator) in self.sound_sources:
			distance = np.sqrt((source_x - x)**2 + (source_y - y)**2)
			for i in range(frame_start, frame_end):
				adjusted_frame_number = int(i - distance * self.frames_per_distance)
				recording[i - frame_start] += generator(adjusted_frame_number)
		
		return recording
