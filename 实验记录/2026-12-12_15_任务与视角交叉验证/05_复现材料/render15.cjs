const {chromium} = require("playwright");
const {pathToFileURL}=require('node:url');
const path=require('node:path'), fs=require('node:fs'), assert=require('node:assert/strict');
(async()=>{
 const [exe,file,output,mode]=process.argv.slice(2),browser=await chromium.launch({executablePath:exe,headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1160,height:900}});
 const errors=[];
 page.on("pageerror",err=>errors.push(String(err)));
 await page.goto(pathToFileURL(path.resolve(file)).href,{waitUntil:"load"});
 await page.evaluate(()=>document.fonts.ready);
 assert.equal(errors.length,0,errors.join("\n"));
 assert.equal(await page.locator("img").count(),4);
 assert.ok(await page.evaluate(()=>[...document.images].every(img=>img.naturalWidth===224)));
 const n=await page.locator("#s option").count()-1;
 if(mode==="final")assert.equal(n,8);
 assert.equal(await page.locator("#ledger tbody tr").count(),16*n);
 assert.equal(await page.locator("#grid .matrix td").count(),64);
 await page.selectOption("#f","main");
 assert.equal(await page.locator("#ledger tbody tr").count(),9*n);
 await page.selectOption("#t","T3");
 await page.selectOption("#v","V1");
 await page.selectOption("#s","150120");
 assert.equal(await page.locator("#ledger tbody tr").count(),1);
 const [download]=await Promise.all([page.waitForEvent("download"),page.click("#export")]);
 const data=fs.readFileSync(await download.path(),"utf8");
 assert.equal(data.split("\n").length,5);
 await page.click("#reset");
 assert.equal(await page.locator("#ledger tbody tr").count(),16*n);
 console.log(await page.locator("#takeaway").innerText(),await page.locator("#clusterNote").innerText());
 await page.evaluate(()=>scrollTo(0,0));
 await page.pdf({path:output,printBackground:true,preferCSSPageSize:true});
 await page.locator("section").first().screenshot({path:".cache/exp15-first.png"});
 await page.setViewportSize({width:390,height:844});
 const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
 assert.equal(overflow,0);
 console.log("PASS",n,"scenes, printable report, images, filters, CSV, mobile");
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exit(1)})
