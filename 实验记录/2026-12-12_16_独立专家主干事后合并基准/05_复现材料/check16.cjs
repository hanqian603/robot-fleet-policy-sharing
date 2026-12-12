const {chromium} = require("playwright");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");
const path = require("node:path");
(async()=>{
 const [exe,html,screenshot]=process.argv.slice(2);
 const browser=await chromium.launch({executablePath:exe,headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1120,height:900}});
  const errors=[];
  page.on("pageerror",e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.resolve(html)).href);
  await page.evaluate(()=>document.fonts.ready);
  assert.deepEqual(errors,[]);
  assert.equal(await page.locator("#body tr").count(),8);
  assert.equal(await page.locator("#grid button").count(),80);
  assert.ok(await page.evaluate(()=>document.images.length===4&&[...document.images].every(i=>i.naturalWidth===224)));
  if(screenshot)await page.screenshot({path:screenshot,fullPage:true});
  const check=await page.evaluate(()=>{
    let count=0;
    for(const a of Object.keys(names))for(const b of Object.keys(names)){
      $('method').value=a;$('ref').value=b;update();
      const total=k=>Number(data.summary.find(x=>x.method===k).total);
      if(document.querySelectorAll('.win').length-document.querySelectorAll('.loss').length!==total(a)-total(b))throw Error(a+b);
      count++;
    }
    return count;
  });
  assert.equal(check,64);
  await page.locator("#reset").click();
  await page.locator("#grid button").last().click();
  assert.match(await page.locator("#detail").textContent(),/T4.*160139/);
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log("PASS: 4 images, 80 matched cases, 64 comparisons, last case, mobile width");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
