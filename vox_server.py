import pyaudio
import socket
import threading
# import traceback
import sys

port = 12346
if len(sys.argv) > 1:
    try:
        port = int(sys.argv[1])
    except:
        print("Usage: python3 vox_server.py [port]")
        print(" - port: the port for the server to listen on (default 12345)")
        exit()

RESPEAKER_RATE = 48000
RESPEAKER_CHANNELS = 8 
RESPEAKER_WIDTH = 2
# run getDeviceInfo.py to get index
# refer to input device id
RESPEAKER_INDEX = 1
CHUNK = 1024 * 4
RECORD_SECONDS = 120
WAVE_OUTPUT_FILENAME = "output.wav"

connections = []

running = True

def listen_for_sockets():
    global connections

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        print("Listening on ::" + str(port))
        s.bind(('', port))
        s.listen(5)
        
        while running:
            conn, addr = s.accept()
            connections.append((conn, addr))
            print("Received connection from", addr)

socket_listener_thread = threading.Thread(target=listen_for_sockets)
socket_listener_thread.start()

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

stream = p.open(
        rate=RESPEAKER_RATE,
        format=p.get_format_from_width(RESPEAKER_WIDTH),
        channels=RESPEAKER_CHANNELS,
        input=True,
        input_device_index=RESPEAKER_INDEX,)

print("Recording.")

total_bytes = 0
total_chunks = 0
# send_buffers = {}

try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        
        total_chunks += 1
        total_bytes += len(data)
        
        print(f"Read {total_chunks} chunks; {total_bytes} bytes")

        disconnected_addrs = set()
        for (conn, addr) in connections:
            conn: socket.socket
            conn.setblocking(False)
            try:
                # if addr in send_buffers:
                #     for datum in send_buffers[addr]:
                #         conn.sendall(datum)

                conn.sendall(data)
            except Exception as e:
                print("Socket Exception:", e)
                # errno 11 ("Resource temporarily unavailable") means that the send buffer is full
                # we'll just ignore that chunk for now
                if e.args[0] == 11:
                    continue
                #     if addr not in send_buffers:
                #         send_buffers[addr] = []
                    
                #     send_buffers[addr].append(data)
                
                disconnected_addrs.add(addr)

        if len(disconnected_addrs) > 0:
            connections = [(conn, addr) for (conn, addr) in connections if addr not in disconnected_addrs]

except KeyboardInterrupt:
    print("Interrupted; stopping.")

running = False
socket_listener_thread.join(timeout=1)
for connection, addr in connections:
    connection.close()

print("* done recording")

stream.stop_stream()
stream.close()
p.terminate()
