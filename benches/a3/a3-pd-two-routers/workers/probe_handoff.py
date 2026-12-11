#!/usr/bin/env python3
"""Inspect an actual MooncakeHybrid P response and submit its handoff to D.

This checks the worker control-plane contract. A valid D response alone is not
proof of a KV transfer: retain both worker logs/transfer metrics as evidence.
"""
import argparse
import json
from pathlib import Path
import urllib.request
import uuid


def post(url, body, request_id):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        'Content-Type':'application/json', 'X-Request-Id':request_id})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=300) as response:
        return json.load(response)


def describe_handoff(params):
    required = ('remote_block_ids','remote_engine_id','remote_request_id','remote_host','remote_port')
    missing = [field for field in required if field not in params]
    extra = ('remote_num_prompt_tokens','remote_kv_lease_duration')
    return {'missing_hybrid_fields':missing, 'fields':sorted(params),
            'personal_named_mooncake_v2_extra_fields_present':{field:field in params for field in extra},
            'note':'Field presence is diagnostic; it does not certify Router support or actual KV transfer.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefill',default='http://10.145.22.112:7100')
    parser.add_argument('--decode',default='http://10.145.22.113:7100')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    payload = {'model':'dsv41','messages':[{'role':'user','content':'Calculate 2 plus 3. Reply with the number.'}],
               'temperature':0,'max_tokens':1,'stream':False,'ignore_eos':True,
               'kv_transfer_params':{'do_remote_decode':True,'do_remote_prefill':False,
                   'remote_engine_id':None,'remote_block_ids':None,'remote_host':None,'remote_port':None}}
    request_id='pd-handoff-probe-'+uuid.uuid4().hex
    prefill = post(args.prefill+'/v1/chat/completions',payload,request_id)
    (args.output/'prefill-response.json').write_text(json.dumps(prefill,indent=2)+'\n')
    params = prefill.get('kv_transfer_params')
    if not isinstance(params,dict):
        raise RuntimeError('Prefill returned no kv_transfer_params; inspect its Rust frontend/connector before attaching a Router')
    report = describe_handoff(params)
    (args.output/'handoff-contract.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['missing_hybrid_fields'] or params.get('do_remote_prefill') is not True:
        raise RuntimeError(f'Invalid Hybrid handoff: {report}')
    payload['max_tokens']=128
    payload['kv_transfer_params']=params
    decode = post(args.decode+'/v1/chat/completions',payload,request_id)
    (args.output/'decode-response.json').write_text(json.dumps(decode,indent=2)+'\n')
    if decode.get('error') or not decode.get('choices'):
        raise RuntimeError('Decode response did not contain a successful completion')
    print(json.dumps(report,indent=2))
    print('Worker handoff and Decode response received. Check P/D transfer logs or metrics before calling KV transfer verified.')


if __name__=='__main__':
    main()
