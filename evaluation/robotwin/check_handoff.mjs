// Run with a local Chromium, Puppeteer Core and a directory of finished offline reports.
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const dep = process.env.QA_MODULES
const {default: puppeteer} = dep ?
    await import(join(dep,'puppeteer-core/lib/puppeteer/puppeteer-core.js'))
        .catch(()=>import(join(dep,'puppeteer-core/lib/esm/puppeteer/puppeteer-core.js'))) :
    await import('puppeteer-core')
let args = ['--autoplay-policy=no-user-gesture-required','--lang=zh-CN','--disable-background-timer-throttling','--disable-renderer-backgrounding']
if (dep) {
    const {default:chromium}=await import(join(dep,'@sparticuz/chromium/build/esm/index.js'))
        .catch(()=>import(join(dep,'@sparticuz/chromium/build/index.js')))
    args=[...chromium.args,...args]
}
const base=process.argv[2], dest=process.argv[3], pattern=process.argv[4]||''
const docs=JSON.parse(readFileSync(join(base,'html.json'),'utf8')).filter(x=>x.name.includes(pattern))
assert(docs.length)
mkdirSync(dest,{recursive:true})
const checks=[]
const browser=await puppeteer.launch({headless:true,args,executablePath:process.env.CHROME_BIN,protocolTimeout:800000})
try {
for (const item of docs) {
    const page=await browser.newPage(), errors=[], network=[]
    page.setDefaultTimeout(90000)
    page.on('pageerror',err=>errors.push(String(err)))
    page.on('request',req=>{if(/^https?:/.test(req.url()))network.push(req.url())})
    await page.setOfflineMode(true)
    await page.setViewport({width:1400,height:1000,deviceScaleFactor:1})
    const name=item.name.split('/').at(-1).split('.')[0]
    await page.goto(pathToFileURL(join(base,item.name)).href,{timeout:700000,waitUntil:'domcontentloaded'})
    await page.waitForFunction(()=>document.querySelector('#movie')?.readyState>=1||document.querySelector('#movie')?.error)
    let report=await page.evaluate(async ()=>{
        const q=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)]
        let v=q('#movie')
        if(v.error)throw Error('media '+v.error.code+' '+v.error.message)
        const check=async()=>{
            await v.play()
            await new Promise(r=>setTimeout(r,350))
            if(v.paused||v.currentTime<=0)throw Error('no playback')
            v.pause()
            return [v.videoWidth,v.videoHeight,v.duration]
        }
        const val=await check()
        if(!q('#previous').hidden){
          q('#previous').click()
          await check()
          q('#current').click()
          await check()
        }
        const episodes=all('#tasks .pip').length
        const handoff=!!document.getElementById('first')&&!q('#first').hidden
        if(handoff){
          q('#first').click()
          await new Promise(r=>setTimeout(r,350))
          if(!q('#control').textContent.includes('Terra')||v.currentTime<3)throw Error('seek did not reach handoff')
        }
        return {clips:all('script.mp4').length,episodes,handoff,size:val,
            ref:!q('#previous').hidden, caption:q('#title').textContent,
            tracks:all('#trace svg polyline').length,overflow:document.documentElement.scrollWidth-innerWidth}
    })
    assert(report.episodes===item.episodes && report.clips===item.clips)
    assert(report.size[0]===792 && report.size[1]===540 && report.size[2]>0)
    assert(report.tracks===4 && report.overflow<=1)
    const shot=!item.name.includes('tasks/')
    if(shot){
        await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';scrollTo(0,0)})
        await page.screenshot({path:join(dest,name+'-top.png')})
        await page.evaluate(()=>document.getElementById('footage').scrollIntoView())
        await page.screenshot({path:join(dest,name+'-film.png')})
        await page.setViewport({width:390,height:844,deviceScaleFactor:1})
        await page.evaluate(()=>scrollTo(0,0))
        await page.screenshot({path:join(dest,name+'-mobile.png')})
    }
    const extra=await page.evaluate(()=>{
        const e=id=>document.getElementById(id)
        e('scope').value=''
        e('scope').dispatchEvent(new Event('change'))
        e('domain').value='c2r'
        e('domain').dispatchEvent(new Event('change'))
        const selectCount=e('pick').options.length
        e('next').click()
        const randomized=e('title').textContent.includes('C2R')
        const pips=document.querySelectorAll('#tasks .pip')
        pips[0].click()
        const outline=e('title').textContent
        const block=e('scrub').lastElementChild
        block.click()
        return {selectCount,randomized,outline,mobileOverflow:document.documentElement.scrollWidth-innerWidth}
    })
    assert(extra.selectCount===item.episodes/2 && extra.randomized && extra.mobileOverflow<=1,JSON.stringify(extra))
    assert(!errors.length&&!network.length,JSON.stringify({errors,network}))
    await page.close()
    const result={filename:item.name,sha256:item.sha256,...report,...extra,errors,network}
    checks.push(result)
    writeFileSync(join(dest, name+'.json'),JSON.stringify(result,null,2))
    console.log('OFFLINE OK',item.name,report.clips)
}
} finally { await browser.close() }
if (!pattern) writeFileSync(join(base, 'browser.json'),JSON.stringify(checks,null,2)+'\n')
