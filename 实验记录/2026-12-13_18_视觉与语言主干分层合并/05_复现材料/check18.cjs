const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
 const [exe,file,screenshot]=process.argv.slice(2);
 const browser=await chromium.launch({executablePath:exe,headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1190,height:900}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(file)).href);
  await page.evaluate(()=>document.fonts.ready);
  assert.deepEqual(errors,[]);
  for(const [selector,n] of [['.grid button',64],['#all tr',18],['#timing tr',2],['#seeds button',32]]){
   assert.equal(await page.locator(selector).count(),n);
  }
  assert.ok(await page.evaluate(()=>document.images.length===4&&Array.from(document.images).every(x=>x.naturalWidth===224)));
  if(screenshot)await page.screenshot({path:screenshot,fullPage:true});
  assert.equal(await page.evaluate(()=>{
   let n=0;
   for(const a in by)for(const b in by){
    $('a').value=a;$('b').value=b;update();
    const net=$('seeds').querySelectorAll('.win').length-$('seeds').querySelectorAll('.loss').length;
    if(net!==by[a].total-by[b].total)throw Error(a+' vs '+b);
    n++;
   }
   return n;
  }),324);
  await page.locator('.grid button').first().click();
  assert.equal(await page.inputValue('#a'),'V0L0');
  await page.locator('#all button').nth(1).click();
  await page.locator('#seeds button').last().click();
  assert.match(await page.textContent('#detail'),/T4.*180127.*B.*V3L3/);
  for(const width of [320,390,941,1190]){
    await page.setViewportSize({width,height:760});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log('PASS 324 comparisons, 64 heatmap cells, 32 layouts x tasks, 4 image and viewport checks');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
