"""End-to-end protocol check with a newly started local simulator (websockets)."""
import asyncio
import json
import sys
import uuid

from websockets.asyncio.client import connect


async def run(url):
    async with connect(url) as ws:
        async def command(op, **params):
            await ws.send(json.dumps(dict(op=op, request=uuid.uuid4().hex, **params)))
            return json.loads(await ws.recv())

        recipe = 'Teste-' + uuid.uuid4().hex[:8]
        settings = dict(recipe=recipe, temperature=35, rennet=.04, tol=20, within=.9, coverage=1)
        assert not (await command('recipe', **settings))['ok']
        assert (await command('recipe', key='bancada', **settings))['ok']
        assert not (await command('start', recipe=recipe, production=True))['ok']
        lot = (await command('start', recipe=recipe))['running']
        await asyncio.sleep(.5)
    async with connect(url) as ws:
        state = await command('status')
        assert state['running'] == lot
        data = await command('read', lot=lot)
        assert data['rows'] and all(row[3] > 0 for row in data['rows'])
        assert (await command('mark', lot=lot))['ok']
        assert (await command('stop', lot=lot))['ok']
        state = await command('status')
        assert state['lots'][lot]['annotations'] and state['running'] == ''


asyncio.run(run(sys.argv[1] if len(sys.argv)>1 else 'ws://localhost:8080/ws'))
