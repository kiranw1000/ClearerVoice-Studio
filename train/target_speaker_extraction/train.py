import yamlargparse, os, random
import numpy as np
from models.neuroheed.gumbel import SelectionLayer
import torch

from dataloader.dataloader import dataloader_wrapper
from solver import Solver
from subject_embedder import Phase1Solver, Phase2Solver, Phase3Solver


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ['PYTORCH_SEED'] = str(args.seed)
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
    os.environ["NCCL_BLOCKING_WAIT"] = "1"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    device = torch.device('cuda') if args.use_cuda else torch.device('cpu')
    args.device = device

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        print(f"Rank: {args.local_rank}, World size: {args.world_size}, Device: {device}")
        torch.distributed.init_process_group(backend='nccl', rank=args.local_rank, init_method='env://', world_size=args.world_size)

    from networks import network_wrapper
    model = network_wrapper(args)
    if args.distributed: model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device)

    if (args.distributed and args.local_rank ==0) or args.distributed == False: 
        print("started on " + args.checkpoint_dir + '\n')
        print(args)
        print(model)
        print("\nTotal number of parameters: {} \n".format(sum(p.numel() for p in model.parameters())))
        print("\nTotal number of trainable parameters: {} \n".format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_learning_rate)

    train_sampler, train_generator = dataloader_wrapper(args,'train')
    print("Train sampler: loaded")
    _, val_generator = dataloader_wrapper(args, 'val')
    print("Validation sampler: loaded")
    _, test_generator = dataloader_wrapper(args, 'test')
    print("Test sampler: loaded")
    args.train_sampler=train_sampler
    
    match args.phase:
        case "phase1":
            print("Using Phase 1 Solver")
            solver = Phase1Solver(args=args,
                model = model,
                optimizer = optimizer,
                train_data = train_generator,
                validation_data = val_generator,
                test_data = test_generator
                ) 
        case "phase2":
            print("Using Phase 2 Solver")
            solver = Phase2Solver(args=args,
                model = model,
                optimizer = optimizer,
                train_data = train_generator,
                validation_data = val_generator,
                test_data = test_generator
                ) 
        case "phase3":
            print("Using Phase 3 Solver")
            solver = Phase3Solver(args=args,
                model = model,
                optimizer = optimizer,
                train_data = train_generator,
                validation_data = val_generator,
                test_data = test_generator
                ) 
        case _:
            solver = Solver(args=args,
                model = model,
                optimizer = optimizer,
                train_data = train_generator,
                validation_data = val_generator,
                test_data = test_generator
                )

    print("Start training")
    if not args.evaluate_only:
        solver.train()

    # run evaluation script
    if (args.distributed and args.local_rank ==0) or args.distributed == False: 
        print("Start evaluation")
        args.batch_size=1
        args.max_length = 100
        args.distributed = False
        args.world_size = 1
        _, test_generator = dataloader_wrapper(args, 'test')
        solver.evaluate(test_generator)


if __name__ == '__main__':
    print("Parsing arguments")
    parser = yamlargparse.ArgumentParser("Settings")
    
    # Log and Visulization
    parser.add_argument('--seed', type=int)  
    parser.add_argument('--use_cuda', default=1, type=int, help='use cuda')

    parser.add_argument('--config', help='config file path', action=yamlargparse.ActionConfigFile) 
    parser.add_argument('--checkpoint_dir', type=str, help='the name of the log')
    parser.add_argument('--train_from_last_checkpoint', type=int, help='whether to train from a checkpoint, includes model weight, optimizer settings')
    parser.add_argument('--evaluate_only',  type=int, default=0, help='Only perform evaluation')

    # optimizer
    parser.add_argument('--loss_type', type=str, help='snr or sisnr')
    parser.add_argument('--init_learning_rate',  type=float, help='Init learning rate')
    parser.add_argument('--lr_warmup',  type=int, default=0, help='whether to perform lr warmup')
    parser.add_argument('--max_epoch', type=int, help='Number of maximum epochs')
    parser.add_argument('--clip_grad_norm',  type=float, help='Gradient norm threshold to clip')

    # dataset settings
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--accu_grad',type=int, help='whether to accumulate grad')
    parser.add_argument('--effec_batch_size',type=int, help='effective Batch size')
    parser.add_argument('--max_length', type=int, help='max_length of mixture in training')
    parser.add_argument('--num_workers', type=int, help='Number of workers to generate minibatch')
    
    # network settings
    parser.add_argument('--causal', type=int, help='whether the newtwork is causal')
    parser.add_argument('--network_reference', type=dict, help='the nature of auxilary reference signal')
    parser.add_argument('--network_audio', type=dict, help='a dictionary that contains the network parameters')
    parser.add_argument('--init_from', type=str, help='whether to initilize the model weights from a pre-trained checkpoint')

    # others
    parser.add_argument('--mix_lst_path', type=str)
    parser.add_argument('--audio_direc', type=str)
    parser.add_argument('--reference_direc', type=str)
    parser.add_argument('--speaker_no', type=int)
    parser.add_argument('--audio_sr',  type=int, help='audio sampling_rate')
    parser.add_argument('--ref_sr',  type=int, help='reference signal sampling_rate')
    parser.add_argument('--gumbel_selection', type=int, default=False, help='whether to use gumbel selection layer')
    parser.add_argument('--subjects', type=int, default=18, help='number of subjects')
    parser.add_argument('--trials', type=int, default=60, help='number of trials per subject')
    parser.add_argument('--wandb', type=dict, help='wandb configuration')
    parser.add_argument('--contrastive', action='store_true', help='whether to use contrastive samples during training')
    parser.add_argument('--pretraining_type', type=str, default='subject_contrastive', help="Type of contrastive pretraining: 'subject_contrastive' or 'interference_contrastive'", choices=['subject_contrastive', 'interference_contrastive'])
    parser.add_argument('--cross_attention', action='store_true', help='whether to use cross attention between audio and reference branches')

    # Distributed training
    parser.add_argument("--local-rank", default=0, type=int)
    
    # Subject embedding settings
    parser.add_argument('--subject_embedding_type', type=str, default='FiLM')
    parser.add_argument('--phase', type=str, help='training phase: phase1, phase2, phase3, or leave blank for standard training')
    
    args = parser.parse_args()


    # check for single- or multi-GPU training
    args.distributed = False
    args.world_size = 1
    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1
        args.world_size = int(os.environ['WORLD_SIZE'])
    if args.contrastive or args.phase in ['phase1', 'phase2']:
        args.representation_only = True
    else:
        args.representation_only = False
    assert torch.backends.cudnn.enabled, "cudnn needs to be enabled"

    main(args)


