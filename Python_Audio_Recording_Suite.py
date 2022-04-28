import subprocess
import os
import pyaudio
import wave

p = pyaudio.PyAudio()

info = p.get_host_api_info_by_index(0)
numdevices = info.get('deviceCount')
 
for i in range(0, numdevices):
	dev = p.get_device_info_by_host_api_device_index(0, i)
	if dev.get('maxInputChannels') > 0:
		if 'seeed' in dev.get('name'):
			print("Located seeed device index:", i)
			RESPEAKER_INDEX = i
			break

while True:
	name = input("Name for recording: ")

	stream = p.open(
			rate=16000,
			format=p.get_format_from_width(2),
			channels=8,
			input=True,
			input_device_index=RESPEAKER_INDEX,)
	
	CHUNK = 1024
	sr = 16000
	duration = 10
	num_chunks = sr * duration // CHUNK
	frames = []
	
	print("* recording")
	
	total_bytes = 0
	
	while len(frames) < num_chunks:
		data = stream.read(CHUNK)
		frames.append(data)
		
		total_bytes += len(data)
		
		print("Read", len(frames), "chunks;", total_bytes, "bytes", end='\r')
	
	stream.close()
	
	print('\nSaving file')
	
	with open('tmp.wav', 'wb') as wav_out_file:
		wav_out = wave.open(wav_out_file, 'wb')
		wav_out.setnchannels(8)
		wav_out.setsampwidth(2)
		wav_out.setframerate(sr)
		wav_out.writeframes(b''.join(frames))
		wav_out.close()
	
	subprocess.run('./bin/odaslive -c re6_file.cfg'.split(' '))
	os.rename('tmp.wav', './recordings/' + name + '.wav')
	os.rename('tmp.json', './recordings/' + name + '.json')

p.terminate()
