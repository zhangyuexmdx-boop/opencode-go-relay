const http = require('http');

const port = Number(process.env.PORT || 19001);

http
  .createServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks);
      const payload = {
        method: req.method,
        url: req.url,
        headers: {
          authorization: req.headers.authorization,
          'x-opencode-session': req.headers['x-opencode-session'],
          'content-type': req.headers['content-type'],
          accept: req.headers.accept,
          'accept-encoding': req.headers['accept-encoding'],
          'user-agent': req.headers['user-agent'],
        },
        bodyBytes: body.length,
        body: body.toString('utf8'),
      };
      console.log(
        JSON.stringify({
          hit: true,
          method: req.method,
          url: req.url,
          session: req.headers['x-opencode-session'],
          authorization: req.headers.authorization,
          bodyBytes: body.length,
        })
      );
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(payload, null, 2));
    });
  })
  .listen(port, '127.0.0.1', () => console.log('mock listening on ' + port));
