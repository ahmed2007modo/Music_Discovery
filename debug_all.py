import os, sys, json, re
sys.path.insert(0, r'E:\Work\Music Discovery Graph -first demo')
os.environ['SPOTIPY_CLIENT_ID'] = 'e377789b8bb54b69a51b591169e944b2'
os.environ['SPOTIPY_CLIENT_SECRET'] = 'bf72b4ecf2684ba8a2e6bea08930548f'
from spotipy.oauth2 import SpotifyClientCredentials
import spotipy
client_credentials_manager = SpotifyClientCredentials(
    client_id=os.environ['SPOTIPY_CLIENT_ID'],
    client_secret=os.environ['SPOTIPY_CLIENT_SECRET']
)
sp = spotipy.Spotify(client_credentials_manager=client_credentials_manager)
pid = '1idDY2RDS8uNUFcpNTrYd2'
tracks = sp.playlist_tracks(pid)
print('total:', tracks.get('total'))
print('items count:', len(tracks.get('items', [])))
for item in tracks.get('items', [])[:5]:
    t = item.get('track') or item.get('item') or {}
    print('-', t.get('name'), '-', t.get('artists', [{}])[0].get('name'))
