// Mapas privados (Cloudflare Worker): sirve los mapas de mercado desde R2 (mapas/, privado) solo a quien trae una
// clave en la dirección:  https://mapas.<subdominio>.workers.dev/m/<clave>/cali.html
//
// Desde el 27-nov los mapas no van a GitHub Pages: llevan los enlaces a los avisos, son parte del producto (acceso
// completo) y la dirección pública llevaba al repositorio. Cada noche mapa.yml los sube a R2 (mapas/); este Worker
// comprueba la clave, lee el archivo y lo devuelve. Los mapas cargan sus datos con rutas relativas (datos/…), que
// pasan por aquí con la misma clave.
//
//   - Una clave por persona (o una común del piloto): se revoca quitándola de MAPA_CLAVES, sin tocar las demás.
//   - Cada página abierta se anota en R2 por día y por clave (mapas/uso/<fecha>.json): quién (el nombre que se le dio
//     a la clave) y qué mapa. Nada más: ni la IP ni el navegador. No cuentan la vista previa que hace Telegram al
//     mandar el enlace (TelegramBot) ni las peticiones HEAD.
//   - «Referrer-Policy: strict-origin»: al abrir un aviso desde el mapa, el portal ve solo el dominio, nunca la
//     dirección con la clave. No «no-referrer»: los servidores de teselas de OpenStreetMap bloquean («Access blocked»,
//     30-nov) las peticiones sin Referer.
//
// Configuración (Cloudflare → Workers & Pages → mapas → Settings):
//   Secretos:  MAPA_CLAVES  JSON {"<clave>": "<quién>"}, p. ej. {"k3J…": "piloto", "Zx9…": "admin"}. Claves de 24
//              caracteres o más, al azar:  python3 -c "import secrets; print(secrets.token_urlsafe(18))"
//   Bindings:  R2 bucket «fr-scraper-datos» con el nombre DATOS
//   Domains & Routes: la URL workers.dev activada.
// El enlace del informe semanal (con la clave del piloto) va en el secreto MAPA_URL del repositorio:
//   https://mapas.<subdominio>.workers.dev/m/<clave>

const TIPOS = {
  html: "text/html; charset=utf-8", json: "application/json", geojson: "application/geo+json",
  js: "text/javascript", css: "text/css", svg: "image/svg+xml", png: "image/png",
};

export default {
  async fetch(peticion, env, ctx) {
    if (peticion.method !== "GET" && peticion.method !== "HEAD") return texto("", 405);
    const url = new URL(peticion.url);
    const m = url.pathname.match(/^\/m\/([A-Za-z0-9_-]{16,128})(\/.*)?$/);
    if (!m) return texto("No encontrado", 404);
    let claves;
    try {
      claves = JSON.parse(env.MAPA_CLAVES || "{}");
    } catch {
      return texto("Falta configurar el Worker (MAPA_CLAVES)", 500);
    }
    const quien = Object.prototype.hasOwnProperty.call(claves, m[1]) ? claves[m[1]] : null;
    if (!quien) return texto("Este enlace no es válido o ya no está activo.", 403);
    // Sin la barra final, las rutas relativas de los mapas (datos/…) no apuntarían bajo la clave
    if (m[2] === undefined) return Response.redirect(`${url.origin}/m/${m[1]}/`, 302);

    let ruta;
    try {
      ruta = decodeURIComponent(m[2].slice(1)) || "index.html";
    } catch {
      return texto("No encontrado", 404);
    }
    if (ruta.includes("..") || ruta.startsWith("uso/") || ruta.startsWith("/")) return texto("No encontrado", 404);
    const obj = await env.DATOS.get(`mapas/${ruta}`);
    if (!obj) return texto("No encontrado", 404);
    const vistaPrevia = /TelegramBot|WhatsApp|facebookexternalhit/i.test(peticion.headers.get("user-agent") || "");
    if (ruta.endsWith(".html") && peticion.method === "GET" && !vistaPrevia) {
      ctx.waitUntil(anotar(env, quien, ruta).catch(() => {}));
    }

    const ext = ruta.split(".").pop().toLowerCase();
    return new Response(peticion.method === "HEAD" ? null : obj.body, {
      headers: {
        "content-type": TIPOS[ext] || "application/octet-stream",
        "cache-control": "private, max-age=600",
        "x-robots-tag": "noindex, nofollow",
        "referrer-policy": "strict-origin",
      },
    });
  },
};

// mapas/uso/<día de Colombia>.json: {"<quién>": {"cali.html": 3, …}}. A este volumen (unas pocas personas), leer y
// reescribir el archivo del día basta; si dos visitas coinciden en el mismo instante, una puede no contarse.
async function anotar(env, quien, ruta) {
  const dia = new Date(Date.now() - 5 * 3600 * 1000).toISOString().slice(0, 10);
  const clave = `mapas/uso/${dia}.json`;
  const previo = await env.DATOS.get(clave);
  const uso = previo ? await previo.json() : {};
  uso[quien] = uso[quien] || {};
  uso[quien][ruta] = (uso[quien][ruta] || 0) + 1;
  await env.DATOS.put(clave, JSON.stringify(uso), { httpMetadata: { contentType: "application/json" } });
}

function texto(t, status) {
  return new Response(t, {
    status,
    headers: { "content-type": "text/plain; charset=utf-8", "x-robots-tag": "noindex, nofollow" },
  });
}
