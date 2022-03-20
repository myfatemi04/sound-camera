import socket
from time import sleep

host = '172.20.10.10' # input("Host: ")
port = 14000 # int(input("Port: "))
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.connect((host, port))
    while True:
        msg = input() + '\n'
        msg = msg.encode('utf-8')
        s.sendall(len(msg).to_bytes(4, 'big') + msg)
