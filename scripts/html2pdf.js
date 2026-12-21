// Usage : node html2pdf.js entree.html sortie.pdf
const { chromium } = require("playwright");
const { pathToFileURL } = require("url");
(async () => {
  const [src, out] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(pathToFileURL(src).href, { waitUntil: "networkidle" });
  await page.pdf({
    path: out, format: "A4", printBackground: true, displayHeaderFooter: true,
    headerTemplate: "<span></span>",
    footerTemplate: "<div style='font-size:8pt;width:100%;text-align:center;color:#666'>" +
      "<span class='pageNumber'></span> / <span class='totalPages'></span></div>",
    margin: { top: "16mm", bottom: "16mm", left: "16mm", right: "16mm" },
  });
  await browser.close();
})();
