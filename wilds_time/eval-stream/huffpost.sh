#CORAL
#python main.py --dataset=huffpost --method=coral --eval_next_timesteps=3 --coral_lambda=0.9 --num_groups=3 --group_size=2 --mini_batch_size=32 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --split_time=2015 --num_workers=8 --random_seed=6 --log_dir=./checkpoints/huffpost

#GroupDRO
 #python main.py --dataset=huffpost --method=groupdro --eval_next_timesteps=3 --num_groups=3 --group_size=2 --mini_batch_size=32 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --split_time=2015 --num_workers=6 --random_seed=9 --log_dir=./checkpoints/huffpost

#IRM
 #python main.py --dataset=huffpost --method=irm --eval_next_timesteps=3 --irm_lambda=1.0 --irm_penalty_anneal_iters=0 --num_groups=3 --group_size=2 --mini_batch_size=32 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --split_time=2015 --num_workers=8 --random_seed=9 --log_dir=./checkpoints/huffpost

#ERM
 python main.py --dataset=huffpost --method=erm --eval_next_timesteps=3 --mini_batch_size=32 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --split_time=2015 --num_workers=8 --random_seed=9 --log_dir=./checkpoints/huffpost

#LISA
python main.py --dataset=huffpost --method=erm --lisa --eval_next_timesteps=3 --mix_alpha=2.0 --mini_batch_size=32 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --split_time=2015 --num_workers=8 --random_seed=1 --log_dir=./checkpoints/huffpost

#Mixup
python main.py --dataset=huffpost --method=erm --mixup --eval_next_timesteps=3 --mix_alpha=2.0 --mini_batch_size=32 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --split_time=2015 --num_workers=8 --random_seed=1 --log_dir=./checkpoints/huffpost

#A-GEM
 python main.py --dataset=huffpost --method=agem --buffer_size=1000 --mini_batch_size=16 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --eval_next_timesteps=3 --split_time=2015 --random_seed=9 --log_dir=./checkpoints/huffpost

#EWC
python main.py --dataset=huffpost --method=ewc --ewc_lambda=0.5 --online --mini_batch_size=16 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --eval_next_timesteps=3 --split_time=2015 --random_seed=1 --log_dir=./checkpoints/huffpost

#Fine-tuning
python main.py --dataset=huffpost --method=ft --mini_batch_size=16 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --eval_next_timesteps=3 --split_time=2015 --random_seed=1 --log_dir=./checkpoints/huffpost

#SI
python main.py --dataset=huffpost --method=si --si_c=0.1 --epsilon=1e-4 --mini_batch_size=16 --train_update_iter=1000 --lr=2e-5 --weight_decay=0.01 --eval_next_timesteps=3 --split_time=2015 --random_seed=1 --log_dir=./checkpoints/huffpost
