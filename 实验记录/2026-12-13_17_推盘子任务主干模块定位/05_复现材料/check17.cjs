const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
  const [exe,file,screenshot]=process.argv.slice(2);
  const browser=await chromium.launch({executablePath:exe,headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1120,height:960}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.resolve(file)).href);
    await page.evaluate(()=>document.fonts.ready);
    assert.deepEqual(errors,[]);
    for(const [selector,n] of [['#matrix button',16],['#tests tr',8],['#terms div',10],['#grid button',20]]){
      assert.equal(await page.locator(selector).count(),n);
    }
    assert.equal(await page.locator('img').evaluate(e=>e.naturalWidth),224);
    if(screenshot)await page.screenshot({path:screenshot,fullPage:true});
    const checks=await page.evaluate(()=>{
      let n=0;
      for(const a of configs)for(const b of configs){
        select(a,b);
        const net=document.querySelectorAll('#grid .good').length-document.querySelectorAll('#grid .bad').length;
        if(net!==total(a)-total(b))throw Error(a+' vs '+b);
        n++;
      }
      return n;
    });
    assert.equal(checks,256);
    await page.locator('#tests button').first().click();
    assert.equal(await page.inputValue('#a'),'1000');
    assert.equal(await page.inputValue('#b'),'0000');
    await page.locator('#matrix button[data-bits="1010"]').click();
    await page.locator('#grid button').last().click();
    assert.match(await page.textContent('#detail'),/170139.*1010.*0000/);
    for(const width of [320,390,870,1120]){
      await page.setViewportSize({width,height:840});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log('PASS 256 pairs, 16 cells, 8 tests, 10 effects, 20 layouts and 4 viewport widths');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
