echo Listing ipv4 addresses...
ifconfig -a | grep inet
echo Running Python script
python3 vox_server.py $@
