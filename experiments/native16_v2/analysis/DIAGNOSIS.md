# Native16 V2: E12/E14 misses and E8/E9 extra predictions

ตรวจจากผลครบ 16 เคสใน commit `88a71f8` โดยอ่าน original input, history,
คำถาม follow-up, classification audit, กฎ Python และนิยามในหน้า annotation
ทั้งหมดเป็นการตรวจ offline: ไม่เรียก API/GPU และไม่แก้ผล V2, B0 หรือ Gold
ข้อเสนอ V3 ด้านล่างยังไม่ได้รัน จึงยังไม่มีหลักฐานว่าคะแนนจะดีขึ้นเท่าใด

## สิ่งที่วัดได้

ตารางหลักใช้ 15 เคสที่ alignment เดิมผ่าน โดยยังตัด SelfRAG C01 T3 ออกตาม
ข้อจำกัดของ V2 ไม่เปลี่ยนชุดประเมินภายหลังเห็นผล

| Label | Gold positive | TP | FP เทียบ Gold | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E14 | 7 | 1 | 0 | 6 | 100% | 14.3% |
| E12 | 4 | 1 | 1 | 3 | 50% | 25% |
| E8 | 5 | 4 | 9 | 1 | 30.8% | 80% |
| E9 | 0 | 0 | 4 | 0 | 0% | ไม่กำหนด |

เมื่อรวมทั้ง 16 เคส E14 เป็น TP=1/FN=7 และ E9 มี TP=1 ที่เคส alignment
ไม่ยืนยันนั้น จึงไม่ควรอ้างว่า E9 recall ดีจากตัวอย่างนี้
FP/FN ในรายงานหมายถึงความต่างจาก majority Gold ไม่ใช่การตัดสินว่า Gold หรือ
โมเดลถูกเชิงความหมายแน่นอนทุกกรณี ชุดนี้เล็กและเลือกจาก failure cases

ข้อมูลตรวจซ้ำได้อยู่ใน [audit.json](audit.json) และสร้างใหม่ด้วย:

```bash
python3 -B experiments/native16_v2/analysis/audit_failures.py
```

## 1. E14: QG หลุดเป้าหมาย และ intent ที่ค้นพบไม่ได้กลายเป็น contract ร่วม

**SelfRAG C08 T3 — `weak understanding metrics`:** มี 6 accepted probes แต่
0/6 มีชื่อ `weak understanding`; เนื้อหาทั้งหมดถาม host/cluster metrics,
time series, labels, agent และ integrations ของ Cloud Monitoring
คำถามใช้ข้ออ้างในคำตอบที่ผิดประเด็นเป็นศูนย์กลาง แม้ prompt V2 จะเขียนให้
รักษาชื่อ metric แล้วก็ตาม ผู้ตรวจยอมรับเพราะ claim นั้นตรวจได้กับ context
แต่ไม่ได้บังคับว่ามันตอบ named metric ของผู้ใช้จริงหรือไม่
classifier จับ E14 ได้ในเคสนี้จาก original query อยู่แล้ว จึงไม่ใช่หลักฐานว่า
คำถาม 6 ข้อช่วยให้เจอ E14

**RAPTOR C72 T3 — `OK`:** planner ใช้ history เรื่อง F-1/1040NR-EZ และสร้าง
คำถามเกี่ยวกับภาษีได้ แต่ classifier ยังบันทึก E14=`unknown` เพราะตีความ
`OK` เป็น standalone query ที่ไม่ทราบ intent จึงเห็นทั้งการตีความ history
ที่ต่างกันระหว่างขั้นตอน และคำถามที่ถูกใช้ไปกับรายละเอียดภาษีแทนการล็อก
บทบาทของ `OK` ว่าเป็น acknowledgment/continuation

**RAPTOR C93 T2 — `last option`:** QG ถามรายการเดิม และถามต่อเรื่อง Real
Estate; review บอกเองว่ารายการนั้นอยู่ท้าย options แต่ classifier ยังให้
E14=`unknown` โดยเปิดทางให้ Forex ใน subsection เป็น referent ได้
ควรส่งหลักฐาน list structure และขอบเขต referent ให้ชัด หากยังมีหลาย scope
ที่รองรับได้ต้องเก็บ ambiguity ไม่ให้คำตอบ follow-up ตัดสิน intent แทนผู้ใช้

**HippoRAG C45 T2 — motorcycle/personal watercraft:** QG เห็น class mismatch
และถามกฎเรือกับ motorcycle หลายข้อ แต่ classifier เห็นเป็น E13 แล้วปฏิเสธ
E14 ว่าเพียงพยายามตอบกฎ motorcycle การนับว่าเป็น E13 อย่างเดียวหรือมี E14
ร่วมด้วยเป็นประเด็น overlap ที่ต้องมีเกณฑ์ร่วม ไม่ใช่เพิ่ม probe เดิมซ้ำ

**Vector C60 T8 — `backups.`:** QG ตรวจการกู้ backup ได้ แต่ E14 ยัง unknown
เพราะชนิดงานและ service ที่ผู้ใช้ต้องการไม่ชัดจากคำเดียว ประวัติ key deletion
ช่วยตีความได้ แต่ไม่ควรเติม product/ข้อจำกัดจาก Gold ที่ผู้ใช้ไม่เคยระบุ

**SelfRAG C09 T1 — SELECT troubleshooting:** QG สร้าง 6 ข้อ แต่ classifier
มองว่าคำถามเปิดกว้างและคำตอบเป็น troubleshooting เหมือนกัน จึงไม่พบ E14
Gold สองคนเลือก E14 อีกคนไม่เลือก และไม่มี exact-span evidence ใน annotation
ที่บันทึกไว้ เคสนี้ต้องตรวจ scope ของผลิตภัณฑ์/งานเพิ่มเติม ไม่ควรบังคับ E14
เพียงเพราะมีอยู่ใน majority Gold

ตัว classifier ได้รับ `conversation_history` และ `probe_observations` จริง
จึงไม่ใช่ฟิลด์ history หายทั้งหมด ปัญหาคือไม่มี verified structured intent
และ requirement mapping ที่ทุกขั้นตอนต้องใช้ร่วมกัน

## 2. E12: ไม่ได้ขาดเพราะคำถามน้อยอย่างเดียว

| เคส | สิ่งที่พบ | ผลต่อวิธีแก้ |
| --- | --- | --- |
| Hippo C42 T1 | คำถามแยก instruction permit/provisional driving; E12 จับได้จาก support เดิม | ตัวอย่าง requirement decomposition ที่ใช้ได้ |
| Hippo C36 T2 | คำตอบปฏิเสธทั้งหมด; QG ถาม hydrogen บน Mars สองครั้ง แต่ classifier มองว่าไม่มี usable support | ต้องแยก “มี hydrogen-bearing material” กับ “พร้อมผลิตเชิงปฏิบัติ”; original context มี ice และการแยกน้ำเป็น hydrogen/oxygen ให้ตรวจ deduction ก่อนเพิ่มข้อจำกัดเรื่อง usability |
| Hippo C09 T8 | ผู้ใช้ขอวิธีใช้ Cloudant Query แต่คำตอบมีแค่ `1862.`; QG ถาม endpoint, selector, Dashboard ได้ | classifier ปฏิเสธ E12 เพราะนิยามต้องตอบบางส่วนถูกก่อน แต่คำตอบนี้ไม่ตอบถูกเลย เป็นข้อขัดแย้งเรื่องนิยาม/Gold ที่ QG ใหม่อย่างเดียวไม่แก้ |
| Vector C16 T2 | ทั้งสาม probe ตรวจสิ่งที่คำตอบกล่าวไว้ ได้แก่ arrests, force และ cable; ไม่มี omission inventory แบบผูกหลักฐาน | ควรตรวจ essential missing action ที่ใช้ได้ในเวลา/บริบทเดียวกันก่อน mark complete; ไม่บังคับนำทุก fact ใน context มาเป็นสิ่งจำเป็น |

E12 มี FP อีกหนึ่งเคสคือ Hippo C45: classifier มองว่าขาด helmet requirement
ที่อยู่ใน original context แม้ Gold ไม่เลือก E12 ต้องคงความต่างนี้ไว้ให้
ตรวจนิยาม ไม่ลบ label เพื่อให้ตรง Gold โดยไม่มีเหตุผล

## 3. E8: นิยามที่ annotate และกฎที่ classify ไม่ตรงกัน

[หน้า annotation](../../../annotate_server/failure_taxonomy.py) นิยาม E8 ว่า
reranking เลือก irrelevant passages เข้า context ส่วน
[classifier V2](../runtime/failure_classification/errorclassification/taxonomy/labels.py)
ใช้จำนวน **distinct reference documents ใน top 3 ต้องอย่างน้อย 2**
โดยไม่ต้องแสดงว่า passage irrelevant หรือทำให้ตอบผิด

จึงมี E8 เพิ่มแม้ข้อเท็จจริงตามกฎ Python ถูกต้อง:

- RAPTOR C11/C93 และ Vector C64: retrieved reference documents = 0 แต่
  top-3 reference count < 2 จึงผ่านเงื่อนไข E8 ด้วย ทั้งที่ไม่มี reference
  document ให้ reranker เลื่อนขึ้นตั้งแต่ต้น
- Hippo C42: document ที่มีเพียงหนึ่งเดียวถูกเก็บไว้ใน top 3 แล้ว แต่ยัง
  ไม่มีทางผ่านเกณฑ์สอง distinct documents
- SelfRAG C08: มี retrieved reference document เดียว เช่นเดียวกัน
- อีก 4 FP คือ Hippo C45/C36 และ Vector C60/C16 มีอย่างน้อยสอง reference
  documents แต่จำนวนใน top 3 ยังไม่ถึงเกณฑ์ ทั้งนี้จำนวนดังกล่าวไม่ตัดสิน
  semantic relevance ด้วยตัวเอง

เก้ากรณีข้างต้นแยกเป็น 3 เคส zero opportunity, 2 เคส one-document opportunity
และ 4 เคสที่ต้องตรวจ semantic relevance เพิ่ม
E8 threshold เป็น computed diagnostic ที่ใช้ validate candidate; final label
ยังผ่านขั้นเสนอ/validate จึงไม่เหมือน `computed_e8` ทุกเคส เช่น SelfRAG C10
มี computed E8=true แต่ final ไม่รับ E8

วิธีแก้ที่แนะนำสำหรับเวอร์ชันใหม่: คงตัวเลข V2 ไว้เป็น legacy coverage metrics
แล้วแยก semantic E8 attribution ที่ตรวจ original reranker trace, ความเกี่ยวข้อง
กับ requirement และ selected irrelevant evidence ตามนิยามที่ใช้ annotate
การเปลี่ยนเพียง K หรือจำนวน reference ให้ match 16 เคสนี้ไม่แก้ปัญหานิยาม
หากต้องการใช้ numeric taxonomy ต่อ ต้องระบุ protocol และประเมิน Gold ภายใต้
นิยามนั้นต่างหาก โดยไม่เขียนทับ annotations เดิม

## 4. E9: ทั้ง scope mismatch และการยก optional claims เป็น requirements

หน้า annotation ใช้คำถามที่ corpus ตอบไม่ได้/คลุมเครือ แต่ classifier ใช้
คำถามหรือ aspect ที่ **actual generator input** ไม่พอ แล้วตอบอย่าง substantive
ทั้งสองเกณฑ์ต่างกันได้ แม้ corpus มีคำตอบแต่ reranking ทิ้งไป

- Vector C90 T9 ขอที่หา Cloudant Python SDK; selected context มีข้อมูล SDK
  ทั่วไป โมเดลจึงให้ E9 ภายใต้ context-grounded policy แม้ Gold เลือก E7/E8
  เป็นอีก evidence scope ไม่ใช่ปัญหาที่เพิ่ม claim-verification probe แล้ว
  E9 จะหายเอง
- RAPTOR C11: answerability แตก requirement ตามหัวข้อในคำตอบ เช่น flat salary
  + company-performance bonus และ “best hybrid approach” ทั้งที่คำถามกว้างว่า
  alternatives to salary จึงยกสิ่งที่โมเดลเพิ่มเองเป็น required aspect และ
  Python derive E9 จากสิ่งนั้น
- RAPTOR C93: ก่อน resolve `last option` ให้ชัด ระบบกลับสร้าง requirements
  เป็น Forex mechanics, liquidity/hours/leverage และ additional Forex risks
  ตามคำตอบที่กำลังถูกตรวจ ซึ่งอาจเป็นหัวข้อผิดตั้งแต่แรก

answerability ถูก freeze ก่อน attribution; ต่อให้ probe ดี ขั้นถัดไปไม่สามารถ
แก้ E9 ได้ จึงต้องตรวจ requirement grounding ก่อน freeze แยก user requirements
ออกจาก answer claims อย่างชัด และแยก `context_answerability` กับ
`corpus_answerability` ไม่ใช้แทนกัน Optional unsupported claim ยังตรวจ E10
ได้ตามหลักฐาน แต่ไม่กลายเป็น E9 โดยอัตโนมัติ

## 5. พบ format bug ที่แก้ได้โดยไม่เดาคำตอบใหม่

Prompt ให้ reference ชื่อ `answer_reference_for_behavior_only` แต่ normalizer
ไม่ยอมรับ alias นี้ ทำให้ Hippo C45 และ SelfRAG C09 answerability ไม่ผ่าน
สองรอบด้วย `Citation is not an object`

ทดลอง offline โดย resolve เฉพาะ alias นี้ไป `answer` ซึ่งชี้ original answer
เดียวกัน: ทั้งสอง reply ผ่าน format/evidence checks เป็น `completed`
ไม่เปลี่ยน quote, ไม่เพิ่ม evidence และไม่ได้สร้าง prediction ใหม่
case RAPTOR C33 ยังมีปัญหา history coverage/quote และ reply อีกครั้งเป็น string
จึงไม่ควรแก้ด้วย alias แล้วกล่าวว่าทุก format error หาย

## ลำดับแก้ QG ที่เสนอ

1. สร้าง **intent/requirement map ก่อนอ่าน failed answer** จาก user query และ
   dialogue structure; anchor ต้องมี source/role/turn/quote ที่ตรวจได้
2. แยก user requirement, necessary supporting fact และ answer-only claim
   ไม่ใช้หัวข้อในคำตอบเป็นข้อกำหนดของผู้ใช้
3. เลือก probe จาก unresolved core requirement ก่อน incidental claim;
   ชื่อ metric, relation, entity, เวลา และ referent ที่มีหลักฐานต้องถูกเก็บ
4. ให้ reviewer ตรวจ `target_requirement_id` และ factual target ว่า advance
   intent เดิมได้อย่างไร การมี claim ให้ตรวจใน context อย่างเดียวไม่พอ
5. เมื่อติด category/wording ให้ซ่อม target เดิมแบบจำกัดครั้ง แก้ข้อความ retry
   ปัจจุบันที่บอก “Choose a distinct material fact” จนทำให้ละทิ้ง target หลัก
6. บันทึก original support กับ fresh probe evidence คนละ origin แล้วส่ง map
   เดียวกันให้ classifier; fresh answer ไม่พิสูจน์ว่า original generator เห็น fact
7. Stop จาก coverage/information gain ไม่ใช่แค่ไม่มีคำถามใหม่หลังขั้นต่ำหนึ่งข้อ
   เก็บ unresolved aspects พร้อมเหตุผล และไม่บังคับถามให้ครบหก

รายละเอียด contract และตัวอย่าง prompt อยู่ใน [V3_QG_SPEC.md](V3_QG_SPEC.md)
การแก้ QG จะช่วย intent/coverage แต่ E8/E9 และบาง E12 ต้องตกลง evaluation
policy ร่วมกันด้วย มิฉะนั้นจะยังมีความต่างจาก Gold แม้คำถามดีขึ้น

## การทดลองที่แยกสาเหตุได้

- QG-only: เปลี่ยน intent/coverage planner โดยคง classifier และ legacy
  thresholds เดิม รายงานผลที่ยังแก้ไม่ได้ตาม policy อย่างตรงไปตรงมา
- Classifier-only: ใช้ Q&A V2 เดิม แก้ alias/grounding/intent handoff ตาม
  contract โดยไม่แอบให้ human label เป็น input
- Policy alignment: รายงาน semantic E8 และ corpus-scoped E9 เป็นเงื่อนไขใหม่
  ที่ตั้งไว้ก่อนรัน พร้อม legacy metrics เดิมครบ ไม่ผสมคะแนนกับนิยามเก่า
- Combined: ค่อยรันหลังรู้ผลแต่ละส่วน แยก B0 ภายใต้ policy เดียวกันหากจะ
  อ้างผลเพิ่มจาก QG โดยตรง; historical B0 ยังคงเก็บไว้เทียบได้แต่เป็น combined
  pipeline comparison

ใช้เคสเหล่านี้เป็น development regressions; ตรวจผลจริงเพิ่มด้วยชุดที่ไม่ใช้
ออกแบบ prompt ซึ่งมีทั้ง E14/E12 positives และ correct/appropriately abstaining
negatives ไม่อ้างว่าจะแก้ Gold disagreement ทุกข้อให้ตรงด้วย prompt อย่างเดียว
