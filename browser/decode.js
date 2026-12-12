// Independent JavaScript decoder for the included Q4_K to Q5_K fixture only.
const base64 = id => Uint8Array.from(atob(document.getElementById(id).textContent), x => x.charCodeAt(0))
const hex = arr => Array.from(arr, x => x.toString(16).padStart(2,'0')).join('')
const sha = async bytes => hex(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)))
const half=(a,i)=>{
  const bits=a[i]+256*a[i+1], sign=bits&32768?-1:1, exponent=bits>>10&31, m=bits&1023;
  if(exponent===31)throw Error('Nonfinite scale')
  return sign*(exponent===0?m*2**-24:(1024+m)*2**(exponent-25))
}
const scale=(m,i,j)=>{
  let a=m[i+4+(j%4)], b=m[i+8+(j%4)], c=m[i+12+(j%4)]
  let s=j<4?a&63:(c&15)|((a>>6)<<4), z=j<4?b&63:(c>>4)|((b>>6)<<4)
  return [half(m,i)*s,half(m,i+2)*z]
}
const roundEven=x=>{let y=Math.floor(x);return x-y===.5?y+(y&1):Math.round(x)}
async function reconstruct(src,file) {
 let data=new DataView(file.buffer), n=Number(data.getBigUint64(72,true))
 if(n!==79072||await sha(src)!==hex(file.slice(8,40)))throw Error('Base mismatch')
 let out=new Uint8Array(n), at=80,to=0
 while(at<file.length){
  const op=String.fromCharCode(file[at]), pos=Number(data.getBigUint64(at+3,true)), size=data.getUint32(at+11,true), len=data.getUint32(at+15,true)
  const blob=fzstd.decompress(file.subarray(at+19,at+19+len))
  if(op==='R')out.set(blob,to)
  else if(op==='P'&&file[at+1]===12&&file[at+2]===13){
   const blocks=size/176
   for(let b=0;b<blocks;b++){
    const first=pos+144*b,next=to+176*b
    for(let t=0;t<16;t++)out[next+t]=blob[t*blocks+b]
    for(let j=0;j<8;j++){
     const [ds,ms]=scale(src,first,j),[dt,mt]=scale(out,next,j)
     for(let k=0;k<32;k++){
      const pair=(j>>1)*32+k, shift=4*(j&1)
      const v=(src[first+16+pair]>>shift)&15
      const weight=Math.fround(Math.fround(ds*v)-ms)
      const pred=Math.max(0,Math.min(31,roundEven(Math.fround(Math.fround(weight+mt)/(dt||1)))))
      const q=(pred+blob[16*blocks+256*b+32*j+k])&255
      out[next+48+pair]|=(q&15)<<shift
      out[next+16+k]|=(q>>4)<<j
     }
    }
   }
  }else throw Error('Unexpected fixture')
  at+=len+19;to+=size
 }
 const hash=await sha(out)
 if(hash!==hex(file.slice(40,72))||hash!=='23d949ab2fdd2a7f2c8f7f0750e24a26c842ac835ab308e5fcbd4df7c86c1bb0')throw Error('Checksum mismatch')
 return hash
}
