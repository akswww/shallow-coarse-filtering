import os 
import glob
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
import argparse
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

from datetime import datetime, timezone
import time
import torch
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from my_utils.load_model import load_model
from my_utils.naming import run_name, model_tag
from my_utils.my_generation import set_topk, set_coarse_heads, set_coarse_word_snap, set_coarse_swap, my_greedy_generate_standard, my_greedy_generate_selection, two_stage_greedy_generate_selection
from my_baseline.fastkv.utils import set_fastkv, set_fastkv_twostage
from my_baseline.twostage.gem_filter_utils import schedule_row


class LLMNeedleHaystackTester:
    def __init__(self,
                 needle="\nThe best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day.\n",
                 haystack_dir="PaulGrahamEssays",
                 retrieval_question="What is the best thing to do in San Francisco?",
                 results_version = 1,
                 context_lengths_min = 1000,
                 context_lengths_max = 128000,
                 context_lengths_num_intervals = 40,
                 context_lengths = None,
                 document_depth_percent_min = 0,
                 document_depth_percent_max = 100,
                 document_depth_percent_intervals = 10,
                 document_depth_percents = None,
                 document_depth_percent_interval_type = "linear",
                 model_name='',
                 block_schedule='',
                 num_concurrent_requests = 1,
                 save_results = True,
                 save_contexts = True,
                 final_context_length_buffer = 200,
                 seconds_to_sleep_between_completions = None,
                 print_ongoing_status = True,
                 modified=None,
                 topk=None,
                 select_layer_idx=None,
                 fir_select_layer=4,
                 ratio=1.65,
                 coarse_block=1, coarse_block_pool=0,
                 fastkv_cfg=None,
                 chat_template=False,
                 coarse_heads='all',
                 coarse_qwin=16,
                 coarse_word_snap=False,
                 coarse_swap=0
                 ):
        if not needle or not haystack_dir or not retrieval_question:
            raise ValueError("Needle, haystack, and retrieval_question must be provided.")
        
        self.needle = needle
        self.haystack_dir = haystack_dir
        self.retrieval_question = retrieval_question
        self.results_version = results_version
        self.num_concurrent_requests = num_concurrent_requests
        self.save_results = save_results
        self.final_context_length_buffer = final_context_length_buffer
        self.save_contexts = save_contexts
        self.seconds_to_sleep_between_completions = seconds_to_sleep_between_completions
        self.print_ongoing_status = print_ongoing_status
        self.testing_results = []
        self.modified = modified
        self.topk = topk
        self.select_layer_idx = select_layer_idx
        self.fir_select_layer = fir_select_layer
        self.ratio = ratio
        self.coarse_block = coarse_block
        self.coarse_block_pool = coarse_block_pool
        self.fastkv_cfg = fastkv_cfg or {}
        self.chat_template = chat_template

        self.block_schedule = block_schedule
        method = modified or 'fullkv'
        fk_coarse = method == 'fastkv' and 'coarse' in self.fastkv_cfg
        if coarse_heads != 'all' and not (method == 'twostage' or fk_coarse):
            raise ValueError("--coarse_heads needs a coarse stage (twostage, or fastkv with --fastkv_coarse)")
        self.coarse_heads = coarse_heads
        if coarse_qwin != 16 and not (method == 'twostage' or fk_coarse):
            raise ValueError("--coarse_qwin needs a coarse stage (twostage, or fastkv with --fastkv_coarse)")
        self.coarse_qwin = coarse_qwin
        if coarse_word_snap and not (method == 'twostage' or fk_coarse):
            raise ValueError("--coarse_word_snap needs a coarse stage (twostage, or fastkv with --fastkv_coarse)")
        self.coarse_word_snap = coarse_word_snap
        if coarse_swap and not (method == 'twostage' or fk_coarse):
            raise ValueError("--coarse_swap needs a coarse stage (twostage, or fastkv with --fastkv_coarse)")
        self.coarse_swap = coarse_swap
        self.model_version = run_name(
            model_tag(model_name), method, sel=select_layer_idx, topk=topk,
            tsp=self.fastkv_cfg.get('tsp_idx'), tsp_rate=self.fastkv_cfg.get('tsp_rate'),
            retain_rate=self.fastkv_cfg.get('retain_rate'),
            coarse=fir_select_layer if (method == 'twostage' or fk_coarse) else None,
            ratio=ratio, block=coarse_block, pool=coarse_block_pool,
            schedule=block_schedule or None, heads=coarse_heads, tmpl=chat_template,
            qwin=coarse_qwin, snap=coarse_word_snap, swap=coarse_swap)

        if context_lengths is None:
            if context_lengths_min is None or context_lengths_max is None or context_lengths_num_intervals is None:
                raise ValueError("Either context_lengths_min, context_lengths_max, context_lengths_intervals need to be filled out OR the context_lengths_list needs to be supplied.")
            else:
                self.context_lengths = np.round(np.linspace(context_lengths_min, context_lengths_max, num=context_lengths_num_intervals, endpoint=True)).astype(int)
        else:
            self.context_lengths = context_lengths

        if document_depth_percents is None:
            if document_depth_percent_min is None or document_depth_percent_max is None or document_depth_percent_intervals is None:
                raise ValueError("Either document_depth_percent_min, document_depth_percent_max, document_depth_percent_intervals need to be filled out OR the document_depth_percents needs to be supplied.")
            else:
                if document_depth_percent_interval_type == 'linear':
                    self.document_depth_percents = np.round(np.linspace(document_depth_percent_min, document_depth_percent_max, num=document_depth_percent_intervals, endpoint=True)).astype(int)
                elif document_depth_percent_interval_type == 'sigmoid':
                    self.document_depth_percents = [self.logistic(x) for x in np.linspace(document_depth_percent_min, document_depth_percent_max, document_depth_percent_intervals)]
        else:
            self.document_depth_percents = document_depth_percents

        if document_depth_percent_interval_type not in [None, "linear", "sigmoid"]:
            raise ValueError("document_depth_percent_interval_type must be either None, 'linear' or 'sigmoid'. If you'd like your own distribution give a list of ints in via document_depth_percent_intervals")
        
        self.model_name = model_name

        print("loading from %s" % model_name)
        if self.modified != 'h2o':
            self.model_to_test, self.enc = load_model(
                model_name, modified=self._load_modified(), torch_dtype=torch.float16, flash_attention_2=True)
        else:
             self.model_to_test, self.enc = load_model(
                            model_name, modified=self._load_modified(), torch_dtype=torch.float16, flash_attention_2=False)
        if self.modified in ('twostage', 'fastkv'):
            set_coarse_heads(self.model_to_test, coarse_heads)
            if coarse_word_snap:
                set_coarse_word_snap(self.model_to_test, self.enc)
            if coarse_swap:
                set_coarse_swap(self.model_to_test, coarse_swap)
        self.model_to_test_description = model_name
        
        self.evaluation_model = None
        self.debug='debug'
        model_name = model_name.split('/')[-1]

    def logistic(self, x, L=100, x0=50, k=.1):
        if x == 0:
            return 0
        if x == 100:
            return 100
        return np.round(L / (1 + np.exp(-k * (x - x0))), 3)
    
    def bound_evaluate_and_log(self, *args):
        self.evaluate_and_log(*args)

    def run_test(self, args):
        tasks = []
        for context_length in self.context_lengths:
            if context_length < args.s_len or context_length > args.e_len: continue
            for depth_percent in self.document_depth_percents:
                task = self.bound_evaluate_and_log(context_length, depth_percent)

    def generate_prompt(self, context):
        body = (f"This is a very long story book: <book> {context} </book>.\n"
                f" Based on the content of the book, Question: {self.retrieval_question}\nAnswer:")
        if getattr(self, "chat_template", False):
            return self.enc.apply_chat_template(
                [{"role": "user", "content": body}],
                tokenize=False, add_generation_prompt=True)
        test_format = f"<|im_start|> {body}"
        return test_format

    def evaluate_and_log(self, context_length, depth_percent):
        if self.save_results:
            if self.result_exists(context_length, depth_percent):
                print("result exists, skipping")
                return
            else:
                print("result does not exist, testing")

        context = self.generate_context(context_length, depth_percent)

        prompt = self.generate_prompt(context)
        torch.cuda.empty_cache()
        test_start_time = time.time()
        prompt = self.enc(prompt, return_tensors="pt")
        input_ids = prompt['input_ids'].to(self.model_to_test.device)
        attn_mask = prompt["attention_mask"].to(self.model_to_test.device)
        with torch.no_grad():
            if self.modified == 'fastkv':
                cfg = dict(self.fastkv_cfg)
                coarse = cfg.pop('coarse', None)
                if coarse and getattr(self, 'block_schedule', ''):
                    n = input_ids.shape[-1]
                    row = schedule_row(self.block_schedule, n)
                    if n <= 8192 or row is None:
                        coarse = None
                    else:
                        _, r, b, pl = row
                        coarse = dict(coarse, ratio=r, coarse_block=b,
                                      coarse_block_pool=pl)
                if coarse:
                    set_fastkv_twostage(self.model_to_test, **coarse, **cfg)
                else:
                    set_fastkv(self.model_to_test, **cfg)
            elif self.modified:
                set_topk(self.model_to_test, self.topk, mode=self.modified)
            if self.modified == 'gemfilter':
                response = my_greedy_generate_selection(
                    input_ids, attn_mask, self.model_to_test, self.enc, max_gen_len=50, select_layer_idx=self.select_layer_idx)
            elif self.modified == 'twostage':
                response = two_stage_greedy_generate_selection(
                    input_ids, attn_mask, self.model_to_test, self.enc, max_gen_len=50,
                    select_layer_idx=self.select_layer_idx,
                    fir_select_layer=self.fir_select_layer,
                    ratio=self.ratio, coarse_block=self.coarse_block,
                    coarse_block_pool=self.coarse_block_pool,
                    coarse_block_schedule=getattr(self, 'block_schedule', '') or None,
                    coarse_qwin=self.coarse_qwin)
            else:
                response = my_greedy_generate_standard(input_ids, attn_mask, self.model_to_test, self.enc, max_gen_len=50)

        test_end_time = time.time()
        test_elapsed_time = test_end_time - test_start_time
        score = scorer.score(self.needle, response)['rouge1'].fmeasure*10

        results = {
            'model' : self.model_to_test_description,
            'context_length' : int(context_length),
            'depth_percent' : float(depth_percent),
            'version' : self.results_version,
            'needle' : self.needle,
            'model_response' : response,
            'score' : score,
            'test_duration_seconds' : test_elapsed_time,
            'test_timestamp_utc' : datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S%z')
        }

        self.testing_results.append(results)

        if self.print_ongoing_status:
            print (f"-- Test Summary -- ")
            print (f"Duration: {test_elapsed_time:.1f} seconds")
            print (f"Context: {context_length} tokens")
            print (f"Depth: {depth_percent}%")
            print (f"Score: {score}")
            print (f"Response: {response}\n")

        context_file_location = f'{self.model_version.replace(".", "_")}_len_{context_length}_depth_{int(depth_percent*100)}'

        if self.save_contexts:
            results['file_name'] : context_file_location

            if not os.path.exists('contexts'):
                os.makedirs('contexts')

            if not os.path.exists(f'contexts/{self.model_version}'):
                os.makedirs(f'contexts/{self.model_version}')

            with open(f'contexts/{self.model_version}/{context_file_location}_context.txt', 'w') as f:
                f.write(context)
            
        if self.save_results:
            if not os.path.exists('results'):
                os.makedirs('results')
            
            if not os.path.exists(f'results/{self.model_version}'):
                os.makedirs(f'results/{self.model_version}')

            p = f'results/{self.model_version}/{context_file_location}_results.json'
            print("Writing at %s" % p)
            with open(p, 'w') as f:
                json.dump(results, f)

    def result_exists(self, context_length, depth_percent):
        results_dir = 'results/' + self.model_version
        print("Searching existing results at %s" % results_dir)
        if not os.path.exists(results_dir):
            return False
        for filename in os.listdir(results_dir):
            if filename.endswith('.json'):
                with open(os.path.join(results_dir, filename), 'r') as f:
                    result = json.load(f)
                    context_length_met = result['context_length'] == context_length
                    depth_percent_met = result['depth_percent'] == depth_percent
                    version_met = result.get('version', 1) == self.results_version
                    model_met = result['model'] == self.model_name
                    if context_length_met and depth_percent_met and version_met and model_met:
                        return True
        return False

    def generate_context(self, context_length, depth_percent):
        context = self.read_context_files()

        context = self.encode_and_trim(context, context_length)

        context = self.insert_needle(context, depth_percent, context_length)

        return context
    
    def encode_text_to_tokens(self, text):
        return self.enc.encode(text)
    
    def insert_needle(self, context, depth_percent, context_length):
        tokens_needle = self.encode_text_to_tokens(self.needle)
        tokens_context = self.encode_text_to_tokens(context)

        context_length -= self.final_context_length_buffer

        if len(tokens_context) + len(tokens_needle) > context_length:
            tokens_context = tokens_context[:context_length - len(tokens_needle)]

        if depth_percent == 100:
            tokens_new_context = tokens_context + tokens_needle
        else:
            insertion_point = int(len(tokens_context) * (depth_percent / 100))

            tokens_new_context = tokens_context[:insertion_point]

            period_tokens = self.encode_text_to_tokens('.')
            
            while tokens_new_context and tokens_new_context[-1] not in period_tokens:
                insertion_point -= 1
                tokens_new_context = tokens_context[:insertion_point]

            print("insertion at %d" % insertion_point)
            tokens_new_context += tokens_needle + tokens_context[insertion_point:]

        new_context = self.decode_tokens(tokens_new_context)
        return new_context

    def get_context_length_in_tokens(self, context):
        return len(self.enc.encode(context))

    def haystack_files(self):
        # glob returns the essays in directory order, which differs between file systems, so
        # two machines would build different haystacks. <haystack_dir>_order.txt (one file name
        # per line, written from this machine's glob order on 2026-11-14) pins the order
        # everywhere; without the file the behaviour is the old one.
        files = glob.glob(f"{self.haystack_dir}/*.txt")
        order = f"{self.haystack_dir}_order.txt"
        if os.path.exists(order):
            names = [line.strip() for line in open(order) if line.strip()]
            assert sorted(names) == sorted(os.path.basename(f) for f in files), \
                f"{order} does not list the same essays as {self.haystack_dir}"
            files = [os.path.join(self.haystack_dir, name) for name in names]
        return files

    def read_context_files(self):
        context = ""
        max_context_length = max(self.context_lengths)

        while self.get_context_length_in_tokens(context) < max_context_length:
            for file in self.haystack_files():
                with open(file, 'r') as f:
                    context += f.read()
        return context

    def get_tokens_from_context(self, context):
        return self.enc.encode(context)
        
    def decode_tokens(self, tokens, context_length=None):
        return self.enc.decode(tokens[:context_length])

    def encode_and_trim(self, context, context_length):
        tokens = self.get_tokens_from_context(context)
        if len(tokens) > context_length:
            context = self.decode_tokens(tokens, context_length)
        return context
    
    def get_results(self):
        return self.testing_results
    
    def print_start_test_summary(self):
        print ("\n")
        print ("Starting Needle In A Haystack Testing...")
        print (f"- Model: {self.model_name}")
        print (f"- Context Lengths: {len(self.context_lengths)}, Min: {min(self.context_lengths)}, Max: {max(self.context_lengths)}")
        print (f"- Document Depths: {len(self.document_depth_percents)}, Min: {min(self.document_depth_percents)}%, Max: {max(self.document_depth_percents)}%")
        print (f"- Needle: {self.needle.strip()}")
        print ("\n\n")

    def _load_modified(self):
        return self.modified

    def start_test(self, args):
        if self.print_ongoing_status:
            self.print_start_test_summary()
        self.run_test(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--s_len', metavar='N', type=int, help='shortest context length to run')
    parser.add_argument('-e', '--e_len', metavar='N', type=int, help='longest context length to run')
    parser.add_argument('--model_path', type=str, default=None, help='Hugging Face model id or local path')
    parser.add_argument('--model_name', type=str, default=None, help='alternative to --model_path')
    parser.add_argument('--modified', type=str, default=None, help='gemfilter, twostage, fastkv, snapkv or h2o (default: full KV)')
    parser.add_argument('--topk', type=int, default=None, help='KV cache size for gemfilter / twostage')
    parser.add_argument('--select_layer_idx', type=int, default=None, help='GemFilter selection layer')
    parser.add_argument('--fir_select_layer', type=int, default=4, help='coarse selection layer')
    parser.add_argument('--ratio', type=float, default=1.65, help='coarse stage keeps n/ratio tokens')
    parser.add_argument('--coarse_block', type=int, default=1, help='coarse stage block size (1 = token-level)')
    parser.add_argument('--block_schedule', type=str, default='', choices=['', 'v1', 'fastkv_v1'],
                        help="pick ratio, block and pool from the prompt length ('v1' for twostage, 'fastkv_v1' for --fastkv_coarse)")
    parser.add_argument('--coarse_block_pool', type=int, default=0,
                        help='coarse stage block pooling width')
    parser.add_argument('--tsp_idx', type=int, default=15, help='FastKV TSP layer')
    parser.add_argument('--tsp_rate', type=float, default=0.2, help='FastKV: fraction of tokens kept after the TSP layer')
    parser.add_argument('--retain_rate', type=float, default=0.1,
                        help="FastKV: fraction of the prompt kept in each layer's KV cache")
    parser.add_argument('--fastkv_coarse', action='store_true',
                        help="add the coarse stage before FastKV's TSP layer")
    parser.add_argument('--chat_template', action='store_true',
                        help="wrap the prompt in the model's chat template")
    parser.add_argument('--coarse_heads', type=str, default='all', choices=['all', 'lowhalf'],
                        help="heads the coarse stage scores with ('lowhalf' = the half whose q.k weights sit most in the slow RoPE pairs)")
    parser.add_argument('--coarse_qwin', type=int, default=16,
                        help='coarse stage scores with the mean of the last N pre-RoPE queries')
    parser.add_argument('--coarse_word_snap', action='store_true',
                        help='coarse stage keeps whole words: a kept span never ends inside a UUID, number or identifier')
    parser.add_argument('--coarse_swap', type=int, default=0,
                        help='coarse stage gives up N%% of the prompt (its lowest-ranked blocks) and refills as much from the blocks it dropped, ranked by the per-query max score; the total kept is unchanged')
    args = parser.parse_args()

    if(args.model_path is not None):
        assert(args.model_name is None)
        model_name = args.model_path
    else: 
        assert(args.model_name is not None)
        model_name = args.model_name

    ht = LLMNeedleHaystackTester(model_name=model_name, 
                                 save_contexts=True,
                                 save_results=True,
                                 modified=args.modified,
                                 topk=args.topk,
                                 select_layer_idx=args.select_layer_idx,
                                 fir_select_layer=args.fir_select_layer,
                                 ratio=args.ratio,
                                 coarse_block=args.coarse_block,
                                 coarse_block_pool=args.coarse_block_pool,
                                 fastkv_cfg=dict(tsp_idx=args.tsp_idx, tsp_rate=args.tsp_rate,
                                                 retain_rate=args.retain_rate,
                                                 **({'coarse': dict(
                                                        fir_select_layer=args.fir_select_layer,
                                                        ratio=args.ratio,
                                                        coarse_block=args.coarse_block,
                                                        coarse_block_pool=args.coarse_block_pool,
                                                        coarse_qwin=args.coarse_qwin)}
                                                    if args.fastkv_coarse else {})),
                                 chat_template=args.chat_template,
                                 block_schedule=args.block_schedule,
                                 coarse_heads=args.coarse_heads,
                                 coarse_qwin=args.coarse_qwin,
                                 coarse_word_snap=args.coarse_word_snap,
                                 coarse_swap=args.coarse_swap
                                 )

    ht.start_test(args)
